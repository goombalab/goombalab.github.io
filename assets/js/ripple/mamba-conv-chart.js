(function () {
  'use strict';
  const variants = [
    { id: 'baseline', key: 'Mamba-2', color: '#788a97' },
    { id: 'no_conv', key: 'No conv', color: '#ba7439' },
    { id: 'bc_bias', key: 'No conv + B/C bias', color: '#278567' }
  ];

  function radioGroup(name, title, choices, initial, onChange) {
    const fieldset = document.createElement('fieldset');
    fieldset.className = 'rc-mode-switch';
    const legend = document.createElement('legend');
    legend.textContent = title;
    fieldset.append(legend);
    for (const value of choices) {
      const label = document.createElement('label');
      label.className = 'rc-mode-option';
      const input = document.createElement('input');
      input.type = 'radio';
      input.className = 'rc-sr';
      input.name = name;
      input.value = value;
      input.checked = value === initial;
      input.addEventListener('change', () => { if (input.checked) onChange(value); });
      const text = document.createElement('span');
      text.textContent = value;
      label.append(input, text);
      fieldset.append(label);
    }
    return fieldset;
  }

  // Use the same axes for every tokenizer and budget so switching views preserves distances.
  function sharedAxes(groups) {
    const rows = groups.flatMap(group => group.rows);
    const compute = rows.map(row => row.compute);
    const xRange = [Math.min(...compute) / 1.3, Math.max(...compute) * 1.3];
    const xPowers = [];
    for (let p = Math.ceil(Math.log10(xRange[0])); p <= Math.log10(xRange[1]); p++) xPowers.push(p);
    const gains = rows.map(row => row.ce).filter(Number.isFinite);
    const min = Math.min(1, ...gains), max = Math.max(1, ...gains);
    const lowTick = Math.floor((min - 0.035) * 10), highTick = Math.ceil((max + 0.025) * 10);
    const tickStep = highTick - lowTick > 7 ? 2 : 1;
    const yTicks = [];
    for (let i = lowTick; i <= highTick; i++) if (i % tickStep === 0) yTicks.push(i / 10);
    return { xRange, xPowers, yTicks, yRange: [lowTick / 10, highTick / 10], linearY: true };
  }

  function mount() {
    const host = document.getElementById('mamba-conv-efficiency');
    if (!host || host.dataset.mounted) return;
    const { groups } = window.MambaConvData;
    const axes = sharedAxes(groups);
    const root = document.createElement('div');
    root.className = 'ripple-chart-switcher';
    const controls = document.createElement('div');
    controls.className = 'mamba-conv-controls';
    const chartHost = document.createElement('div');
    root.append(controls, chartHost);
    host.append(root);
    let tokenizer = 'Llama 2', tpp = 20, chart;
    function render() {
      const group = groups.find(group => group.tokenizer === tokenizer && group.tpp === tpp);
      const series = variants.map(variant => ({
        key: variant.key, color: variant.color,
        observations: group.rows.filter(row => row.variant === variant.id)
          .sort((a, b) => a.compute - b.compute)
          .map(row => ({
            c: row.compute, loss: row.loss, ce: row.ce, scale: row.scale,
            filled: group.fit.fit_scales.includes(row.scale),
            inside: !row.extrapolated, finite: Number.isFinite(row.ce)
          }))
      })).filter(s => s.observations.length);
      const pinned = chart?.pinnedSeries;
      if (chart) chart.destroy();
      root.dataset.group = group.id;
      chart = window.RippleCharts.mountEfficiency(chartHost, { series }, {
        ...axes, baseline: variants[0].key, defaultSeries: series[series.length - 1].key,
        initialSeries: series.some(s => s.key === pinned) ? pinned : undefined,
        gainLabel: value => `${value.toFixed(Math.abs(value - 1) < 0.0005 ? 5 : 3)}×`,
        markerLabels: ['Within baseline fit range (90m-350M)', 'Requires baseline extrapolation (760M)'],
        caption: 'Compute efficiency relative to baseline Mamba-2'
      });
    }
    controls.append(
      radioGroup('mamba-conv-tokenizer', 'Tokenizer', ['Llama 2', 'Llama 3'], tokenizer,
        value => { tokenizer = value; render(); }),
      radioGroup('mamba-conv-budget', 'Tokens per parameter', [20, 40], tpp,
        value => { tpp = value; render(); })
    );
    render();
    host.dataset.mounted = 'true';
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', mount, { once: true });
  else mount();
})();
