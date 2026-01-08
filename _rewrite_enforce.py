import pathlib
path=pathlib.Path('src/hsf/defense/hsf_core.py')
text=path.read_text(encoding='utf-8')
start=text.find('            def enforce')
end=text.find('# ------------------------------------------------------------------ #\n    # Internal helpers', start)
if start==-1 or end==-1:
    raise SystemExit('marker not found')
lines = [
    '    def enforce(self) -> None:',
    '        # Ablation version: shared layers use inertia scaling; special layers keep original grads.',
    '        if not self.layer_param_names or self.energy_model is None or not self.energy_thresholds:',
    '            return',
    '',
    '        for layer_name in self.layer_param_names.keys():',
    '            flat_grad = self._flatten_layer_grad(layer_name)',
    '            if flat_grad is None or flat_grad.numel() == 0:',
    '                continue',
    '',
    '            g_vec = flat_grad.detach().cpu().numpy().astype(np.float64)',
    '            g_applied = g_vec',
    '',
    '            if layer_name in self.shared_layers:',
    '                if layer_name not in self.energy_thresholds:',
    '                    continue',
    '                tau = self.energy_thresholds[layer_name]',
    '                delta = self.inertia_buffer',
    '                energy = self.energy_model.score_layer(layer_name, g_vec)',
    '                if energy <= tau:',
    '                    g_applied = g_vec',
    '                elif energy <= tau + delta:',
    '                    scale = max(self.inertia_gamma, 1.0 - self.inertia_beta * (energy - tau) / max(delta, 1e-8))',
    '                    self._scale_layer_grad(layer_name, scale)',
    '                    g_applied = g_vec * scale',
    '                else:',
    '                    scale = max(self.inertia_gamma, 1e-3)',
    '                    self._scale_layer_grad(layer_name, scale)',
    '                    g_applied = g_vec * scale',
    '                if self.ema_beta > 0:',
    '                    self.energy_model.update_threshold_ema(layer_name, energy, beta=self.ema_beta)',
    '            elif layer_name in self.special_layers:',
    '                g_applied = g_vec',
    '',
    '            if self.energy_model is not None and layer_name in self.energy_thresholds:',
    '                energy_applied = self.energy_model.score_layer(layer_name, g_applied) if g_applied is not None else float("inf")',
    '                if energy_applied <= self.energy_thresholds[layer_name] and np.linalg.norm(g_applied) > 0:',
    '                    buf = self.trusted_buffers.setdefault(layer_name, [])',
    '                    buf.append(g_applied)',
    '                    if len(buf) > self.trusted_maxlen:',
    '                        buf.pop(0)',
    '',
    '        self._step += 1',
    '        if self.shadow_update_interval > 0 and (self._step % self.shadow_update_interval == 0):',
    '            self._refresh_from_trusted()',
    '',
]
new_func='\n'.join(lines)+'\n'
path.write_text(text[:start] + new_func + text[end:], encoding='utf-8')
print('rewrite enforce without docstring')
