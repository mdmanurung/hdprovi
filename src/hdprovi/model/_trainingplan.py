"""Training plan of HDProVI: scvi's adversarial plan with epoch metrics logged once per epoch."""

from __future__ import annotations

import warnings

import pandas as pd
import torch
from lightning.pytorch.loggers.logger import rank_zero_experiment
from lightning.pytorch.utilities.data import extract_batch_size
from scvi import REGISTRY_KEYS, settings
from scvi.train import AdversarialTrainingPlan

from hdprovi._scvi_compat import SimpleExperiment, SimpleLogger, _compute_kl_weight


def _log_dtype() -> torch.dtype:
    """The dtype Lightning accumulates logged values in (float32 unless the default is float64)."""
    default = torch.get_default_dtype()
    return default if default in (torch.float32, torch.float64) else torch.float32


# Eager forward and backward passes run on a side stream before a training step is
# captured, as torch's CUDA graph guide asks; their draws, buffers and gradients are undone.
_GRAPH_WARMUP_STEPS = 2


def _graph_layout(batch, loss_kwargs):
    """A key fixing the tensors a captured step reads, or None when a step cannot be captured.

    Dense CUDA tensors are copied into static buffers before each replay, so their shape,
    strides and dtype are the key; plain numbers in ``loss_kwargs`` are baked into the graph,
    so their value is.
    """
    parts = []
    for prefix, values in (("batch", batch), ("loss", loss_kwargs)):
        if not isinstance(values, dict):
            return None
        for name, value in values.items():
            if isinstance(value, torch.Tensor):
                if value.layout != torch.strided or value.device.type != "cuda" or value.requires_grad:
                    return None
                parts.append((prefix, name, tuple(value.shape), value.stride(), value.dtype, value.device))
            elif prefix == "loss" and isinstance(value, bool | int | float):
                parts.append((prefix, name, type(value), value))
            else:
                return None
    return tuple(parts)


def _static_like(values: dict) -> dict:
    """Uninitialised buffers with the shapes, strides and dtypes of the tensors in ``values``."""
    return {
        name: torch.empty_strided(value.shape, value.stride(), dtype=value.dtype, device=value.device)
        if isinstance(value, torch.Tensor)
        else value
        for name, value in values.items()
    }


def _set_sync_debug_mode(mode) -> None:
    """Set torch's sync debug mode without its once-per-process prototype-feature warning."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        torch.cuda.set_sync_debug_mode(mode)


def _copy_into(static: dict, values: dict) -> None:
    for name, value in values.items():
        if isinstance(value, torch.Tensor) and static[name] is not value:
            static[name].copy_(value)


def _detach_tree(obj):
    if isinstance(obj, torch.Tensor):
        return obj.detach()
    if isinstance(obj, dict):
        return {k: _detach_tree(v) for k, v in obj.items()}
    return obj


def _record_loss_output_streams(loss_out, stream: torch.cuda.Stream) -> None:
    """Record ``stream`` on CUDA tensors inside ``loss_out`` read during metric accumulation."""
    for field_name in (
        "loss",
        "reconstruction_loss_sum",
        "kl_local_sum",
        "kl_global_sum",
        "extra_metrics",
    ):
        value = getattr(loss_out, field_name, None)
        if isinstance(value, torch.Tensor):
            if value.is_cuda:
                value.record_stream(stream)
        elif isinstance(value, dict):
            for item in value.values():
                if isinstance(item, torch.Tensor) and item.is_cuda:
                    item.record_stream(stream)


def _detach_loss_output(loss_out):
    """Drop ``grad_fn`` / ``AccumulateGrad`` references while keeping exact CUDA storage pointers for replay."""
    for field_name in (
        "loss",
        "reconstruction_loss",
        "kl_local",
        "kl_global",
        "classification_loss",
        "logits",
        "true_labels",
        "extra_metrics",
        "reconstruction_loss_sum",
        "kl_local_sum",
        "kl_global_sum",
    ):
        if hasattr(loss_out, field_name):
            object.__setattr__(loss_out, field_name, _detach_tree(getattr(loss_out, field_name)))
    return loss_out


class _BufferedExperiment(SimpleExperiment):
    """scvi's :class:`SimpleExperiment` that keeps the logged rows and builds ``data`` on read.

    The parent enlarges one pandas DataFrame per metric with ``.loc`` on every call, which
    costs about 0.1 ms per metric each epoch while the device waits on the host. This class
    records each ``(time point, value)`` and builds the same DataFrames once, when ``data``
    is first read. When a metric's time points are 0, 1, 2, ... (one row per epoch, the
    case of every fit) and its values are Python floats, the frame is built directly:
    object column, ``RangeIndex`` named after the time point, as the enlargements give.
    Any other metric replays the parent's ``.loc`` calls. Once ``data`` has been read,
    further calls write into those frames as the parent does.
    """

    def __init__(self):
        # metric -> (time point name, [(time point, value), ...]) in the order logged.
        self._rows: dict[str, tuple[str, list]] = {}
        self._frames: dict[str, pd.DataFrame] | None = None

    @property
    def data(self) -> dict[str, pd.DataFrame]:
        if self._frames is None:
            self._frames = {}
            for metric, (time_point_name, rows) in self._rows.items():
                self._frames[metric] = self._build_frame(metric, time_point_name, rows)
        return self._frames

    @staticmethod
    def _build_frame(metric: str, time_point_name: str, rows: list) -> pd.DataFrame:
        """The DataFrame the parent's ``.loc`` enlargements give for these rows."""
        last = {}
        for time_point, value in rows:
            last[time_point] = value
        labels = list(last)
        if all(type(t) is int for t in labels) and labels == list(range(len(labels))):
            values = [value for _, value in rows]
            if all(type(v) is float for v in values):
                index = pd.RangeIndex(len(labels), name=time_point_name)
                return pd.DataFrame({metric: pd.Series(list(last.values()), index=index, dtype=object)})
        frame = pd.DataFrame(columns=[metric])
        frame.index.name = time_point_name
        for time_point, value in rows:
            frame.loc[time_point, metric] = value
        return frame

    def log_metrics(self, metrics: dict, step: int | None = None) -> None:
        """Record metrics, as the parent does."""
        if self._frames is not None:
            super().log_metrics(metrics, step)
            return
        if "step" in metrics:
            time_point = metrics.pop("step")
            time_point_name = "step"
        elif "epoch" in metrics:
            time_point = metrics.pop("epoch")
            time_point_name = "epoch"
        else:
            time_point = step
            time_point_name = "step"
        for metric, value in metrics.items():
            if isinstance(value, torch.Tensor):
                value = value.item()
            if metric not in self._rows:
                self._rows[metric] = (time_point_name, [])
            self._rows[metric][1].append((time_point, value))


class _BufferedSimpleLogger(SimpleLogger):
    """scvi's default :class:`SimpleLogger` with a :class:`_BufferedExperiment`."""

    @property
    @rank_zero_experiment
    def experiment(self):
        """Return the experiment object associated with this logger."""
        if self._experiment is None:
            self._experiment = _BufferedExperiment()
        return self._experiment


class HDProVITrainingPlan(AdversarialTrainingPlan):
    """:class:`~scvi.train.AdversarialTrainingPlan` that logs its epoch metrics once per epoch.

    The parent calls ``self.log`` for every metric on every minibatch. Lightning then
    moves each metric's state to the value's device and accumulates it in Python, which
    costs about as much as a forward pass. With the default ``on_step=False`` and
    ``on_epoch=True`` only the epoch means reach the history. This plan keeps those sums
    itself, with Lightning's arithmetic (``sum + value * batch_size``, then
    ``sum / count``), and logs each mean once, at the end of the epoch, in the order
    the parent logs them. The logged values are equal to the parent's bit for bit.
    ``kl_weight`` is logged per step as before, on the steps Lightning writes to the
    logger. With ``on_step=True``, ``on_epoch=False`` or a distributed strategy the
    parent's steps run unchanged.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Per mode: metric name -> [running sum tensor or None, cell count].
        self._epoch_sums: dict[str, dict[str, list]] = {"train": {}, "validation": {}}
        self._elbo_updated = {"train": False, "validation": False}
        # The captured training step (see _graphed_step); False once capture is ruled out.
        self._step_graph = None
        # The captured validation forward (see _graphed_validation_forward), as above.
        self._val_graph = None
        # The stream a replayed training step's metric additions run on (see training_step).
        self._metric_stream = None
        # (cell count, device) -> the count as a tensor, the divisor of an epoch mean.
        self._count_tensors: dict = {}

    def _record_train_metric_streams(self, stream: torch.cuda.Stream) -> None:
        """Record ``stream`` on every CUDA tensor in train epoch sums and ``self.train_metrics``."""
        seen: set[int] = set()

        def _mark(obj) -> None:
            if isinstance(obj, torch.Tensor):
                if obj.is_cuda and id(obj) not in seen:
                    seen.add(id(obj))
                    obj.record_stream(stream)
            elif isinstance(obj, list | tuple):
                for item in obj:
                    _mark(item)
            elif isinstance(obj, dict):
                for item in obj.values():
                    _mark(item)

        for total, _ in self._epoch_sums["train"].values():
            _mark(total)
        for metric in self.train_metrics.values():
            if isinstance(metric, torch.nn.Module):
                for sub in metric.modules():
                    for buf in sub.buffers(recurse=False):
                        _mark(buf)
                    for state_name in getattr(sub, "_defaults", ()):
                        _mark(getattr(sub, state_name, None))

    def _join_metric_stream(self) -> None:
        """Make the current stream wait for metric additions and claim CUDA tensor ownership."""
        if self._metric_stream is not None:
            current = torch.cuda.current_stream(self.device)
            current.wait_stream(self._metric_stream)
            self._record_train_metric_streams(current)

    def _graph_allowed(self) -> bool:
        """Whether a training step may be captured: one CUDA device, plain precision, no adversary or query surgery."""
        trainer = self.trainer
        return (
            self.device.type == "cuda"
            and self.adversarial_classifier is False
            and trainer.world_size == 1
            and str(trainer.precision) in ("32-true", "64-true")
            and not getattr(self.module, "_frozen_reference_slices", None)
        )

    def _capture_step(self, batch, layout, backward: bool = True):
        """Capture one training step's forward and backward in a CUDA graph, or return False.

        With ``backward=False`` only the forward is captured and the gradients are not touched.

        The graph reads the batch and the tensors of ``loss_kwargs`` from static buffers and
        writes the gradients into static tensors bound to the parameters. Warm-up and capture
        leave the CUDA generator, the module's buffers (BatchNorm statistics) and the
        gradients as they were. A forward pass that synchronises with the host (a value read
        on the host, a host-to-device copy) cannot be captured, and the step stays eager.
        """
        params = list(self.module.parameters())
        static_batch = _static_like(batch)
        static_kwargs = _static_like(self.loss_kwargs)
        _copy_into(static_batch, batch)
        _copy_into(static_kwargs, self.loss_kwargs)
        rng_state = torch.cuda.get_rng_state(self.device)
        buffers = [buffer.detach().clone() for buffer in self.module.buffers()]

        def undo():
            torch.cuda.set_rng_state(rng_state, self.device)
            with torch.no_grad():
                for buffer, saved in zip(self.module.buffers(), buffers, strict=True):
                    buffer.copy_(saved)
            if backward:
                for param in params:
                    param.grad = None

        side = torch.cuda.Stream(self.device)
        side.wait_stream(torch.cuda.current_stream(self.device))
        debug_mode = torch.cuda.get_sync_debug_mode()
        scvi_loss = None
        try:
            _set_sync_debug_mode("error")
            with torch.cuda.stream(side):
                for _ in range(_GRAPH_WARMUP_STEPS):
                    undo()
                    _, _, scvi_loss = self.forward(static_batch, loss_kwargs=static_kwargs)
                    if backward:
                        self.manual_backward(scvi_loss.loss)
                    scvi_loss = None
        except RuntimeError:
            scvi_loss = None
            return False
        finally:
            _set_sync_debug_mode(debug_mode)
            torch.cuda.current_stream(self.device).wait_stream(side)
            undo()

        graph = torch.cuda.CUDAGraph()
        # The module forks work that no loss term reads (replayed draws, collapse metrics)
        # onto side streams it lists here; they are joined to the capture stream after the
        # backward, so that work runs beside the forward and backward in the graph.
        deferred: list[torch.cuda.Stream] | None = [] if hasattr(self.module, "_deferred_joins") else None
        if deferred is not None:
            self.module._deferred_joins = deferred
        try:
            with torch.cuda.graph(graph):
                _, _, scvi_loss = self.forward(static_batch, loss_kwargs=static_kwargs)
                if backward:
                    self.manual_backward(scvi_loss.loss)
                for stream in deferred or ():
                    torch.cuda.current_stream(self.device).wait_stream(stream)
            scvi_loss = _detach_loss_output(scvi_loss)
        except RuntimeError:
            scvi_loss = None
            undo()
            return False
        finally:
            if deferred is not None:
                self.module._deferred_joins = None
        if not torch.equal(torch.cuda.get_rng_state(self.device), rng_state):
            torch.cuda.set_rng_state(rng_state, self.device)
        grads = [param.grad for param in params]
        return layout, graph, static_batch, static_kwargs, scvi_loss, params, grads

    def _graphed_step(self, batch):
        """Run a training step's forward and backward as a CUDA graph replay, or return None.

        The first step whose batch layout can be captured is captured; every later step with
        the same layout replays it (a different layout, such as the smaller last minibatch,
        runs eagerly). The replay launches the same kernels, with the same random draws, as
        the eager step, and assigns fresh gradients as ``zero_grad`` followed by
        ``backward`` does. The optimizer step stays eager.
        """
        if self._step_graph is False:
            return None
        layout = _graph_layout(batch, self.loss_kwargs)
        if layout is None:
            return None
        if self._step_graph is None:
            if not self._graph_allowed():
                self._step_graph = False
                return None
            self._step_graph = self._capture_step(batch, layout)
            if self._step_graph is False:
                return None
        captured_layout, graph, static_batch, static_kwargs, scvi_loss, params, grads = self._step_graph
        if layout != captured_layout:
            return None
        _copy_into(static_batch, batch)
        _copy_into(static_kwargs, self.loss_kwargs)
        # An eager step since the last replay bound new gradient tensors: bind the static ones.
        for param, grad in zip(params, grads, strict=True):
            if param.grad is not grad:
                param.grad = grad
        graph.replay()
        return scvi_loss

    def _graphed_validation_forward(self, batch, batch_idx):
        """Run a validation step's forward as a CUDA graph replay, or return None.

        The first minibatch of a validation pass fixes the layout: it is captured when no
        graph of that layout exists, and every minibatch with that layout replays it. Other
        layouts, such as the smaller last minibatch, run eagerly. The replay launches the
        same kernels, with the same random draws, as the eager forward.
        """
        if self._val_graph is False:
            return None
        layout = _graph_layout(batch, self.loss_kwargs)
        if layout is None:
            return None
        if self._val_graph is None or (batch_idx == 0 and layout != self._val_graph[0]):
            if not self._graph_allowed():
                self._val_graph = False
                return None
            self._val_graph = self._capture_step(batch, layout, backward=False)
            if self._val_graph is False:
                return None
        captured_layout, graph, static_batch, static_kwargs, scvi_loss, _, _ = self._val_graph
        if layout != captured_layout:
            return None
        _copy_into(static_batch, batch)
        _copy_into(static_kwargs, self.loss_kwargs)
        graph.replay()
        return scvi_loss

    def _step_kl_weight(self):
        """Return this step's ``kl_weight`` on the device, matching the parent property's value and dtype.

        The property copies a new host tensor to the device on every read, and that copy
        waits for the device. Once a training step is captured, the value is written into
        that step's static buffer with ``fill_`` instead, so the host does not wait.
        """
        klw = float(
            _compute_kl_weight(
                self.current_epoch,
                self.global_step,
                self.n_epochs_kl_warmup,
                self.n_steps_kl_warmup,
                self.max_kl_weight,
                self.min_kl_weight,
            )
        )
        if isinstance(self._step_graph, tuple):
            static = self._step_graph[3].get("kl_weight")
            if isinstance(static, torch.Tensor) and static.dtype == torch.get_default_dtype() and static.dim() == 0:
                # fill_ rounds the double to the buffer's dtype as torch.tensor(klw) does.
                return static.fill_(klw)
        return torch.tensor(klw, device=self.device)

    def _per_epoch_logging(self) -> bool:
        return not self.on_step and bool(self.on_epoch) and not self.use_sync_dist

    def _step_logs_reach_logger(self) -> bool:
        """Whether Lightning writes this training step's on-step metrics to the logger."""
        connector = getattr(self.trainer, "_logger_connector", None)
        if connector is None:
            return True
        return bool(connector.should_update_logs or self.trainer.fast_dev_run)

    def _accumulate(self, mode: str, name: str, value, batch_size: int) -> None:
        """Add one minibatch's value to the epoch sum, as Lightning's mean reduction does."""
        if isinstance(value, torch.Tensor):
            value = value.detach()
        else:
            value = torch.tensor(value, device=self.device, dtype=_log_dtype())
        if value.dtype not in (torch.float32, torch.float64):
            value = value.to(_log_dtype())
        value = value.squeeze()
        entry = self._epoch_sums[mode].setdefault(name, [None, 0])
        if entry[0] is None:
            entry[0] = torch.tensor(0.0, dtype=_log_dtype(), device=value.device)
        entry[0] = entry[0] + value * batch_size
        entry[1] += batch_size

    @torch.inference_mode()
    def _update_epoch_metrics(self, loss_output, metrics, mode: str) -> None:
        """Update the ELBO metric and the sums of the extra metrics for one minibatch."""
        n_obs_minibatch = loss_output.n_obs_minibatch
        metrics[f"elbo_{mode}"].update(
            reconstruction_loss=loss_output.reconstruction_loss_sum,
            kl_local=loss_output.kl_local_sum,
            kl_global=loss_output.kl_global_sum,
            n_obs_minibatch=n_obs_minibatch,
        )
        self._elbo_updated[mode] = True
        for key in loss_output.extra_metrics_keys:
            met = loss_output.extra_metrics[key]
            if isinstance(met, torch.Tensor) and met.shape != torch.Size([]):
                warnings.warn(
                    f"Extra tracked metrics {key} should be 0-d tensors. It will not be logged",
                    UserWarning,
                    stacklevel=settings.warnings_stacklevel,
                )
                continue
            self._accumulate(mode, f"{key}_{mode}", met, n_obs_minibatch)

    def _count_tensor(self, count: int, device) -> torch.Tensor:
        """``torch.tensor(count, device=device)``, made once per count and device."""
        key = (count, device)
        divisor = self._count_tensors.get(key)
        if divisor is None:
            # Validation ends under inference mode; the divisor is also used outside it.
            with torch.inference_mode(False):
                divisor = torch.tensor(count, device=device)
            self._count_tensors[key] = divisor
        return divisor

    def _log_epoch_metrics(self, metrics, mode: str, loss_name: str, prog_bar: bool) -> None:
        """Log the epoch means in the parent's order (loss, ELBO metrics, extras), then reset."""
        sums = self._epoch_sums[mode]
        for name, (total, count) in sums.items():
            if name == loss_name and count > 0:
                mean = total / self._count_tensor(count, total.device)
                self.log(name, mean, on_step=False, on_epoch=True, prog_bar=prog_bar, batch_size=1)
        if self._elbo_updated[mode]:
            self.log_dict(metrics, on_step=False, on_epoch=True)
        for name, (total, count) in sums.items():
            if name != loss_name and count > 0:
                mean = total / self._count_tensor(count, total.device)
                self.log(name, mean, on_step=False, on_epoch=True, batch_size=1)
        for entry in sums.values():
            entry[0], entry[1] = None, 0
        self._elbo_updated[mode] = False

    def training_step(self, batch, batch_idx):
        """Training step for adversarial training, with the epoch metrics summed in place."""
        if not self._per_epoch_logging():
            return super().training_step(batch, batch_idx)
        # The last step's metric additions read the graph's outputs and write the epoch sums:
        # they finish before this step's replay overwrites the one or an eager step adds to the other.
        self._join_metric_stream()
        kl_weight = None
        if "kl_weight" in self.loss_kwargs:
            kl_weight = self._step_kl_weight()
            self.loss_kwargs.update({"kl_weight": kl_weight})
            if self._step_logs_reach_logger():
                self.log("kl_weight", kl_weight, on_step=True, on_epoch=False)

        scvi_loss = self._graphed_step(batch)
        if scvi_loss is not None:
            opts = self.optimizers()
            opt1 = opts[0] if isinstance(opts, list) else opts
            # The metric additions run on their own stream, beside the optimizer's kernels,
            # in the same order as on the current stream.
            if self._metric_stream is None:
                self._metric_stream = torch.cuda.Stream(self.device)
            self._metric_stream.wait_stream(torch.cuda.current_stream(self.device))
            # Claim CUDA tensors allocated on the current stream before _metric_stream reads/drops them.
            self._record_train_metric_streams(self._metric_stream)
            _record_loss_output_streams(scvi_loss, self._metric_stream)
            with torch.cuda.stream(self._metric_stream):
                self._accumulate("train", "train_loss", scvi_loss.loss, extract_batch_size(batch))
                self._update_epoch_metrics(scvi_loss, self.train_metrics, "train")
            opt1.step()
            if scvi_loss.extra_metrics is not None and len(scvi_loss.extra_metrics.keys()) > 0:
                self.prepare_scib_autotune(scvi_loss.extra_metrics, "training")
            # The graph overwrites its outputs on the next replay; return a copy.
            return scvi_loss.loss.detach().clone()

        if kl_weight is None:
            kl_weight = self.kl_weight
        kappa = 1 - kl_weight if self.scale_adversarial_loss == "auto" else self.scale_adversarial_loss
        batch_tensor = batch[REGISTRY_KEYS.BATCH_KEY]

        opts = self.optimizers()
        if not isinstance(opts, list):
            opt1 = opts
            opt2 = None
        else:
            opt1, opt2 = opts

        inference_outputs, _, scvi_loss = self.forward(batch, loss_kwargs=self.loss_kwargs)
        z = inference_outputs["z"]
        loss = scvi_loss.loss
        orig_loss = loss
        # fool classifier if doing adversarial training
        if self.adversarial_classifier is not False and kappa > 0:
            fool_loss = self.loss_adversarial_classifier(z, batch_tensor, False)
            loss = loss + fool_loss * kappa

        self._accumulate("train", "train_loss", loss, extract_batch_size(batch))
        self._update_epoch_metrics(scvi_loss, self.train_metrics, "train")
        opt1.zero_grad()
        self.manual_backward(loss)
        opt1.step()

        # train adversarial classifier
        if opt2 is not None:
            loss = self.loss_adversarial_classifier(z.detach(), batch_tensor, True)
            loss *= kappa
            opt2.zero_grad()
            self.manual_backward(loss)
            opt2.step()

        if scvi_loss.extra_metrics is not None and len(scvi_loss.extra_metrics.keys()) > 0:
            self.prepare_scib_autotune(scvi_loss.extra_metrics, "training")

        return orig_loss

    def validation_step(self, batch, batch_idx):
        """Validation step, with the epoch metrics summed in place.

        In ``eval()`` mode, ``HDProVAE._regular_inference`` skips the dead TotalVI encoder
        and replays its RNG draws directly (``skip_eval``) whenever observed library sizes
        are used, regardless of BatchNorm settings. On one CUDA device the forward of a
        full-size minibatch is replayed from a CUDA graph.
        """
        if not self._per_epoch_logging():
            return super().validation_step(batch, batch_idx)
        scvi_loss = self._graphed_validation_forward(batch, batch_idx)
        if scvi_loss is None:
            _, _, scvi_loss = self.forward(batch, loss_kwargs=self.loss_kwargs)
        self._accumulate("validation", "validation_loss", scvi_loss.loss, extract_batch_size(batch))
        self._update_epoch_metrics(scvi_loss, self.val_metrics, "validation")

        if scvi_loss.extra_metrics is not None and len(scvi_loss.extra_metrics.keys()) > 0:
            self.prepare_scib_autotune(scvi_loss.extra_metrics, "validation")

    def _kl_warmup_complete(self) -> bool:
        """Whether KL annealing has reached ``max_kl_weight`` so validation ELBO is stationary."""
        if "kl_weight" not in self.loss_kwargs:
            return True
        return float(self.loss_kwargs["kl_weight"]) >= float(self.max_kl_weight)

    def on_train_epoch_end(self):
        """Log the training epoch means, then step a training-metric plateau scheduler after KL warm-up."""
        self._join_metric_stream()
        self._log_epoch_metrics(self.train_metrics, "train", "train_loss", prog_bar=True)
        if not self.reduce_lr_on_plateau or self._kl_warmup_complete():
            super().on_train_epoch_end()

    def on_validation_epoch_end(self) -> None:
        """Log the validation epoch means, then step a validation-metric plateau scheduler after KL warm-up."""
        self._log_epoch_metrics(self.val_metrics, "validation", "validation_loss", prog_bar=False)
        if not self.reduce_lr_on_plateau or self._kl_warmup_complete():
            super().on_validation_epoch_end()
