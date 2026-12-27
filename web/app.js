const $ = id => document.getElementById(id)
const c = model.info
const stats = c.stats
const pct = v => (100 * v).toFixed(2) + '%'
const list = n => Array.from({ length: n }, (_, i) => i)
const defaultSeq = $('seq').value

$('stats').innerHTML = [
  ['参数量', c.params.toLocaleString()],
  ['编码 / 解码', c.N + ' / ' + c.N],
  ['注意力头', c.h],
  ['隐藏维 / FFN', c.d_model + ' / ' + c.d_ff],
  ['Token 准确率', pct(stats.tokens / (9 * stats.samples))],
  ['整句准确率', pct(stats.exact / stats.samples)]
].map(([a, b]) => '<div class="stat"><span>' + a + '</span><b>' + b + '</b></div>').join('')

const descriptions = [
  ['源端嵌入', '将输入数字映射为向量并叠加正弦位置编码。', '[B, 10] → [B, 10, 32]', 'src_embed(src)'],
  ['目标端嵌入', '将已生成前缀映射为目标端向量。', '[B, t] → [B, t, 32]', 'tgt_embed(tgt)'],
  ['编码器自注意力', '源序列全双向自注意力，4 个头并行聚合上下文。', '[B, 10, 32] → [B, 10, 32]', 'self_attn(x, x, x, mask)'],
  ['逐位置前馈', '线性升维、ReLU 激活后再投影回隐藏维度。', '32 → 64 → 32', 'feed_forward(x)'],
  ['层归一化', '采用 Pre-LN，子层计算前归一化并加回残差。', '[B, L, 32] → [B, L, 32]', 'a_2 * (x - mean) / (std + 1e-6) + b_2'],
  ['因果自注意力', '屏蔽未来位置，第 t 步仅读取前 t 位前缀。', '[B, t, 32] → [B, t, 32]', 'self_attn(x, x, x, tgt_mask)'],
  ['交叉注意力', '解码器作为 Query 检索编码器输出的 Key 与 Value。', '[B, t, 32] + [B, 10, 32] → [B, t, 32]', 'src_attn(x, m, m, src_mask)'],
  ['输出预测', '线性映射至词表并取最大概率，循环生成 9 位。', '[B, 32] → [B, 11]', 'generator(out[:, -1])']
]

const blocks = document.querySelectorAll('[data-i]')
for (const el of blocks) {
  el.onclick = el.onmouseenter = () => {
    blocks.forEach(v => v.classList.toggle('chosen', el === v))
    const [name, explain, dims, code] = descriptions[el.dataset.i]
    $('detail').innerHTML =
      '<h3>' + name + '</h3>' +
      '<p>' + explain + '</p>' +
      '<div class="spec-list">' +
        '<code>' + dims + '</code>' +
        '<code>' + code + '</code>' +
      '</div>' +
      '<a class="link" href="#attention">查看注意力矩阵 →</a>'
  }
}
document.querySelector('[data-i="6"]').click()

const color = v => 'rgb(' + [
  Math.round(245 - 215 * v),
  Math.round(247 - 183 * v),
  Math.round(252 - 77 * v)
].join(',') + ')'


// A browser illustration, independent of the measured framework report.
function maskDemo() {
  const scores = [1, 3, 2, 0]
  const initial = [true, false, true, true]
  let keep = initial.slice()
  const buttons = scores.map((score,i) => {
    const button = document.createElement('button')
    button.onclick = () => {
      if (keep[i] && keep.filter(Boolean).length === 1) return
      keep[i] = !keep[i]
      update()
    }
    $('mask-input').append(button)
    return button
  })
  function update() {
    const replace = keep.map(k => !k)
    const filled = scores.map((s,i) => replace[i] ? -1e9 : s)
    const chosen = scores.map((s,i) => keep[i] ? s : -1e9)
    const exp = filled.map(s => Math.exp(s - Math.max(...filled)))
    const total = exp.reduce((a,b) => a + b, 0)
    const weights = exp.map(x => x / total)
    const count = keep.filter(Boolean).length
    buttons.forEach((b,i) => {
      b.setAttribute('aria-pressed', !keep[i])
      b.setAttribute('aria-label', '第 ' + (i+1) + ' 位，分数 ' + scores[i] + '，切换屏蔽')
      b.disabled = keep[i] && count === 1
      b.innerHTML = scores[i] + '<small>' + (keep[i] ? '保留' : '屏蔽') + '</small>'
    })
    function row(values, test) {
      return values.map((x,i) => '<span class="' + (test[i] ? 'hit' : '') + '">' +
        (test[i] ? '真' : '假') + '<small>→ ' + (x === -1e9 ? '−1e9' : x) + '</small></span>').join('')
    }
    $('mask-fill').innerHTML = row(filled, replace)
    $('mask-keep').innerHTML = row(chosen, keep)
    $('mask-prob').innerHTML = weights.map(w => '<span>' + (w*100).toFixed(1) +
      '%<i style="width:' + w*100 + '%"></i></span>').join('')
    const blocked = scores.map((_,i) => i+1).filter((_,i) => !keep[i])
    $('mask-caption').textContent = blocked.length
      ? '第 ' + blocked.join('、') + ' 位在两边都被设为 −1e9，权重为 0。其余位置重新分配 100% 的权重。'
      : '所有分数都保留。试试屏蔽最高分 3，看权重如何重新分配。'
  }
  $('mask-reset').onclick = () => { keep = initial.slice(); update() }
  update()
}
maskDemo()

function renderCompare() {
  const a = comparison
  if (!a || a.id !== c.id || a.cases?.length !== 6) return
  const trained = a.cases.find(v => v.name === 'trained')
  if (!trained || a.maps?.length !== 3) return
  const fmt = n => n === 0 ? '0' : n.toExponential(2)
  const pass = a.cases.filter(v => v.ok).length
  $('compare-card').hidden = $('ms-panel').hidden = $('ms-json').hidden = false
  $('compare').textContent = 'PyTorch 与华为昇思 MindSpore · 缩放点积注意力 · ' + pass + ' / 6 项通过'
  $('ms-empty').hidden = true
  $('ms-status').textContent = trained.ok ? '与 PyTorch 在容差内一致' : '未通过数值验证'
  $('ms-status').className = trained.ok ? 'ms-ok' : 'ms-fail'
  $('ms-weight').textContent = fmt(trained.metrics.weights.max)
  $('ms-out').textContent = fmt(trained.metrics.out.max)
  const maps = a.maps.map(m => m.flat())
  const peak = Math.max(...maps[2])
  const cols = a.maps[0][0].length
  const labels = ['PyTorch','昇思 MindSpore','绝对误差']
  const cells = [], readings = []
  function inspect(i) {
    const pos = '第 ' + (1 + Math.floor(i / cols)) + ' 行 · 第 ' + (1 + i % cols) + ' 列'
    $('ms-point').textContent = '第 1 头 · ' + pos + '　·　点选格子对照数值'
    readings.forEach((el,j) => { el.textContent = j === 2 ? fmt(maps[j][i]) : maps[j][i].toPrecision(9) })
    cells.forEach((cell,k) => cell.classList.toggle('chosen', k % maps[0].length === i))
  }
  maps.forEach((m,j) => {
    const panel = document.createElement('div')
    panel.textContent = labels[j]
    const grid = document.createElement('div')
    grid.className = 'ms-matrix'
    grid.style.gridTemplateColumns = 'repeat(' + cols + ',1fr)'
    m.forEach((v,i) => {
      const cell = document.createElement('button')
      cell.setAttribute('aria-label', labels[j] + ' 第' + (1+Math.floor(i/cols)) + '行第' + (1+i%cols) + '列 ' + v)
      cell.style.background = j === 2 ? 'rgba(217,119,6,' + (.05 + .95*v/(peak || 1)) + ')' : color(v)
      cell.onclick = cell.onfocus = cell.onmouseenter = () => inspect(i)
      cells.push(cell)
      grid.append(cell)
    })
    panel.append(grid)
    const value = document.createElement('output')
    readings.push(value)
    panel.append(value)
    $('ms-maps').append(panel)
  })
  $('ms-scale').textContent = fmt(peak)
  inspect(maps[2].indexOf(peak))
}
renderCompare()

const trainHistory = [
  [1, 2.8562, 2.6058], [2, 2.5571, 2.3193], [3, 2.3544, 2.2234], [4, 2.2356, 2.0959],
  [5, 2.1202, 1.9608], [6, 2.0101, 1.8522], [7, 1.9173, 1.7519], [8, 1.8290, 1.6689],
  [9, 1.7403, 1.5245], [10, 1.6414, 1.3583], [11, 1.5324, 1.1765], [12, 1.4123, 0.9859],
  [13, 1.2866, 0.7616], [14, 1.1139, 0.5125], [15, 0.9184, 0.3110], [16, 0.7499, 0.1576],
  [17, 0.5885, 0.0997], [18, 0.4536, 0.0500], [19, 0.3439, 0.0426], [20, 0.2880, 0.0128]
]

const trainSeq = [3, 8, 2, 5, 7, 4, 9, 6, 2]
const trainShift = [0.94, 1.06, 0.91, 1.08, 1.02, 0.96, 1.05, 0.92, 1.06]
const trainWrongGuess = [6, 2, 8, 9, 5, 7, 4, 2, 6]
let trainEpoch = 14, trainPos = 4, trainTimer

const stopTrain = () => {
  clearInterval(trainTimer)
  trainTimer = null
}

function renderTrain() {
  const [ep, trn, val] = trainHistory[trainEpoch - 1]
  $('train-readout').textContent = '第 ' + ep + ' / 20 轮'

  // Per-position visual Loss & Prediction for trainSeq at current epoch
  const items = trainSeq.map((tgt, i) => {
    const loss = val * trainShift[i]
    const p = Math.exp(-loss)
    const ok = p >= 0.45
    const pred = ok ? tgt : trainWrongGuess[i]
    return {
      inp: i === 0 ? 'S' : trainSeq[i - 1],
      tgt,
      pred,
      p,
      loss,
      ok
    }
  })

  const cur = items[trainPos]
  const meanLoss = items.reduce((s, v) => s + v.loss, 0) / items.length
  const high = cur.loss > 1
  const lossBarPct = Math.min(100, Math.max(8, (cur.loss / 2.9) * 100)).toFixed(0)
  const meanBarPct = Math.min(100, Math.max(6, (meanLoss / 2.9) * 100)).toFixed(0)
  const stageLabel = meanLoss > 1.5 ? '误差高' : (meanLoss > 0.2 ? '收敛中' : '已收敛')

  const inpRow = '<div class="t-row"><span class="t-label">前缀输入</span>' +
    items.map((it, i) => '<div class="t-cell' + (i === 0 ? ' bos' : '') + (i === trainPos ? ' active' : '') + '" data-pos="' + i + '">' + it.inp + '</div>').join('') + '</div>'
  const tgtRow = '<div class="t-row"><span class="t-label">目标答案</span>' +
    items.map((it, i) => '<div class="t-cell tgt' + (i === trainPos ? ' active' : '') + '" data-pos="' + i + '">' + it.tgt + '</div>').join('') + '</div>'
  const predRow = '<div class="t-row"><span class="t-label">模型预测</span>' +
    items.map((it, i) => '<div class="t-cell ' + (it.ok ? 'ok' : 'err') + (i === trainPos ? ' active' : '') + '" data-pos="' + i + '"><span>' + it.pred + '</span><span class="conf"><i style="width:' + Math.max(10, Math.round(it.p * 100)) + '%"></i></span></div>').join('') + '</div>'
  const arrowsRow = '<div class="t-arrows"><span></span>' +
    items.map((_, i) => '<span class="' + (i === trainPos ? 'active' : '') + '">↓</span>').join('') + '</div>'
  const lossRow = '<div class="t-row"><span class="t-label">每位误差</span>' +
    items.map((it, i) => {
      const h = Math.min(100, Math.max(10, (it.loss / 2.9) * 100)).toFixed(0)
      return '<div class="t-cell loss-cell ' + (it.ok ? 'ok' : 'err') + (i === trainPos ? ' active' : '') + '" data-pos="' + i + '"><span class="loss-meter"><i style="height:' + h + '%"></i></span></div>'
    }).join('') + '</div>'

  $('backprop').innerHTML =
    '<div class="train-grid">' + inpRow + tgtRow + predRow + arrowsRow + lossRow + '</div>' +
    '<div class="bp-summary">' +
      '<div class="bp-panel">' +
        '<span class="bp-kicker">第 ' + (trainPos + 1) + ' 位 · 交叉熵</span>' +
        '<div class="bp-formula">−log(p) · <b class="' + (high ? 'high' : '') + '">' + (cur.ok ? '偏低' : '偏高') + '</b></div>' +
        '<div class="bp-meter"><i class="' + (high ? 'high' : '') + '" style="width:' + lossBarPct + '%"></i></div>' +
      '</div>' +
      '<div class="bp-arrow">→</div>' +
      '<div class="bp-panel">' +
        '<span class="bp-kicker">9 位平均 Loss</span>' +
        '<div class="bp-formula"><b class="' + (meanLoss > 1 ? 'high' : '') + '">' + stageLabel + '</b></div>' +
        '<div class="bp-meter"><i class="' + (meanLoss > 1 ? 'high' : '') + '" style="width:' + meanBarPct + '%"></i></div>' +
      '</div>' +
      '<div class="bp-arrow rev">→</div>' +
      '<div class="bp-panel rev">' +
        '<span class="bp-kicker">反向传播 · 更新权重</span>' +
        '<div class="bp-formula"><b>Out → Dec → Enc</b></div>' +
        '<div class="bp-subline"><span class="bp-pill-up">↑ 调高 ' + cur.tgt + '</span><span class="bp-pill-down">↓ 压低其余</span></div>' +
      '</div>' +
    '</div>'

  document.querySelectorAll('#bp-stages [data-ep]').forEach(btn => {
    btn.classList.toggle('active', +btn.dataset.ep === trainEpoch)
  })

  // Loss SVG chart (visual-first, clean high/low axis)
  const W = 880, H = 250, L = 36, R = 18, T = 16, B = 32
  const pw = W - L - R, ph = H - T - B
  const lx = i => L + (i / (trainHistory.length - 1)) * pw
  const ly = v => T + (1 - v / 3) * ph
  const trnPts = trainHistory.map((d, i) => lx(i).toFixed(1) + ',' + ly(d[1]).toFixed(1)).join(' ')
  const valPts = trainHistory.map((d, i) => lx(i).toFixed(1) + ',' + ly(d[2]).toFixed(1)).join(' ')
  const areaPts = L + ',' + (T + ph) + ' ' + valPts + ' ' + (L + pw) + ',' + (T + ph)
  const ax = lx(trainEpoch - 1)
  const yTicks = [[3, '高'], [1.5, ''], [0, '低']].map(([v, label]) => {
    const y = ly(v).toFixed(1)
    return '<line x1="' + L + '" y1="' + y + '" x2="' + (W - R) + '" y2="' + y + '" stroke="rgba(20,20,19,0.08)" stroke-width="1"/>' +
      (label ? '<text x="' + (L - 10) + '" y="' + (+y + 5) + '" text-anchor="end">' + label + '</text>' : '')
  }).join('')
  const xTicks = [[1, 'Ep 1'], [10, 'Ep 10'], [20, 'Ep 20']].map(([e, label]) => {
    const x = lx(e - 1).toFixed(1)
    return '<text x="' + x + '" y="' + (H - 8) + '" text-anchor="middle">' + label + '</text>'
  }).join('')
  const stepW = pw / (trainHistory.length - 1)
  const hits = trainHistory.map((d, i) => {
    const x = Math.max(L, lx(i) - stepW / 2)
    return '<rect class="hit" data-epoch="' + d[0] + '" x="' + x.toFixed(1) + '" y="' + T + '" width="' + stepW.toFixed(1) + '" height="' + ph + '" fill="transparent"/>'
  }).join('')

  $('loss-chart').innerHTML =
    '<svg class="chart-svg" viewBox="0 0 ' + W + ' ' + H + '">' +
      '<defs><linearGradient id="valFill" x1="0" y1="0" x2="0" y2="1">' +
        '<stop offset="0%" stop-color="#2563eb" stop-opacity="0.16"/>' +
        '<stop offset="100%" stop-color="#2563eb" stop-opacity="0"/>' +
      '</linearGradient></defs>' +
      yTicks + xTicks +
      '<polygon points="' + areaPts + '" fill="url(#valFill)"/>' +
      '<polyline points="' + trnPts + '" fill="none" stroke="#64748b" stroke-width="2" stroke-dasharray="5 4" stroke-linecap="round" stroke-linejoin="round"/>' +
      '<polyline points="' + valPts + '" fill="none" stroke="#2563eb" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>' +
      '<line x1="' + ax.toFixed(1) + '" y1="' + T + '" x2="' + ax.toFixed(1) + '" y2="' + (T + ph) + '" stroke="rgba(20,20,19,0.2)" stroke-width="1" stroke-dasharray="3 3"/>' +
      '<circle cx="' + ax.toFixed(1) + '" cy="' + ly(trn).toFixed(1) + '" r="4.5" fill="#64748b" stroke="#fff" stroke-width="2"/>' +
      '<circle cx="' + ax.toFixed(1) + '" cy="' + ly(val).toFixed(1) + '" r="5.5" fill="#2563eb" stroke="#fff" stroke-width="2"/>' +
      hits +
    '</svg>'
}

$('backprop').onclick = $('backprop').onmouseover = e => {
  const cell = e && e.target && e.target.closest ? e.target.closest('[data-pos]') : null
  if (!cell) return
  const pos = +cell.dataset.pos
  if (pos !== trainPos) {
    trainPos = pos
    renderTrain()
  }
}

$('bp-stages').onclick = e => {
  const btn = e && e.target && e.target.closest ? e.target.closest('[data-ep]') : null
  if (!btn) return
  stopTrain()
  trainEpoch = +btn.dataset.ep
  renderTrain()
}

$('train-play').onclick = () => {
  stopTrain()
  trainEpoch = 1
  renderTrain()
  trainTimer = setInterval(() => {
    trainEpoch++
    renderTrain()
    if (trainEpoch >= trainHistory.length) stopTrain()
  }, 320)
}

$('loss-chart').onmousemove = $('loss-chart').onclick = e => {
  const hit = e && e.target && e.target.closest ? e.target.closest('[data-epoch]') : null
  if (!hit) return
  stopTrain()
  const ep = +hit.dataset.epoch
  if (ep !== trainEpoch) {
    trainEpoch = ep
    renderTrain()
  }
}
renderTrain()

let data = null, step = 0, focusStep = 0, timer, selected = 0
const stop = () => clearInterval(timer)

function bars(p, names) {
  const peak = Math.max(...p)
  return p.map((v, i) =>
    '<div class="bars' + (v === peak && v > 0 ? ' top' : '') + '">' +
      '<span>' + names[i] + '</span>' +
      '<div><i style="width:' + (v * 100) + '%"></i></div>' +
    '</div>'
  ).join('')
}

function crossRow(stepIdx) {
  const heads = data.att.cross[c.N - 1]
  return heads[0][stepIdx].map((_, j) => heads.reduce((s, a) => s + a[stepIdx][j], 0) / heads.length)
}

function draw() {
  const { x, y, p } = data
  const active = focusStep > 0 && focusStep <= step ? focusStep : step
  const weights = active ? crossRow(active - 1) : null
  const isWrong = active > 0 && y[active - 1] !== x[active - 1]
  const strokeColor = isWrong ? '#be123c' : '#2563eb'

  const encTokens = ['S', ...x]
  const encRow = '<div class="line"><span class="row-tag">Encoder</span>' + encTokens.map((v, j) => {
    const w = weights ? weights[j] : 0
    const high = w > 0.45
    const style = weights && w > 0.03
      ? ' style="background:' + color(w) + ';border-color:' + (w > 0.25 ? 'rgba(37,99,235,0.35)' : 'var(--border)') + (high ? ';color:#fff' : '') + '"'
      : ''
    return '<div class="tile' + (j === 0 ? ' bos' : '') + (high ? ' att-high' : '') + '"' + style + '><span>' + v + '</span></div>'
  }).join('') + '</div>'

  let svgPaths = ''
  if (weights) {
    const x2 = active * 100 + 50
    svgPaths = weights.map((w, j) => {
      if (w < 0.015) return ''
      const x1 = j * 100 + 50
      const sw = (1.1 + w * 5.8).toFixed(2)
      const op = (0.08 + w * 0.86).toFixed(2)
      return '<path d="M' + x1 + ',4 C' + x1 + ',44 ' + x2 + ',40 ' + x2 + ',80" fill="none" stroke="' + strokeColor + '" stroke-width="' + sw + '" stroke-opacity="' + op + '" stroke-linecap="round"/>' +
        (w > 0.14 ? '<circle cx="' + x1 + '" cy="4" r="3.5" fill="' + strokeColor + '" fill-opacity="' + op + '"/>' : '')
    }).join('') + '<circle cx="' + x2 + '" cy="80" r="4.5" fill="' + strokeColor + '"/>'
  }
  const flowRow = '<div class="flow-canvas"><span class="flow-label">Attention</span>' +
    '<svg class="flow-svg" viewBox="0 0 1000 84" preserveAspectRatio="none" aria-hidden="true">' + svgPaths + '</svg></div>'

  const decRow = '<div class="line"><span class="row-tag">Decoder</span>' +
    '<div class="tile bos"><span>S</span></div>' +
    y.map((v, i) => {
      const idx = i + 1
      const decoded = i < step
      const wrong = decoded && x[i] !== v
      const conf = decoded ? p[i][v] : 0
      const cls = [
        'tile out',
        !decoded ? 'pending' : '',
        active === idx ? 'now' : '',
        wrong ? 'wrong' : ''
      ].filter(Boolean).join(' ')
      const bar = decoded ? '<span class="conf"><i style="width:' + (conf * 100).toFixed(1) + '%"></i></span>' : ''
      return '<div class="' + cls + '" data-step="' + idx + '" title="' + (decoded ? '第 ' + idx + ' 步 · ' + (conf * 100).toFixed(1) + '%' : '') + '"><span>' + (decoded ? v : '·') + '</span>' + bar + '</div>'
    }).join('') + '</div>'

  const hits = y.slice(0, step).filter((v, i) => v === x[i]).length
  const statusBadge = step === 9
    ? (hits === 9 ? '<span class="badge ok">全部匹配</span>' : '<span class="badge err">存在错误</span>')
    : ''
  const prefixText = active
    ? '<span class="prefix-chip' + (isWrong ? ' err' : '') + '">[S' + (active > 1 ? ' ' + y.slice(0, active - 1).join(' ') : '') + '] → <b>' + y[active - 1] + '</b></span>'
    : ''

  $('tokens').innerHTML =
    '<div class="flow-stage">' + encRow + flowRow + decRow + '</div>' +
    '<div class="status-line"><div class="status-left"><span>第 ' + step + ' / 9 步</span>' + statusBadge + '</div>' +
    (step ? '<span class="hint">悬停或点击输出位切换步骤</span>' : '') + '</div>'

  if (!active) {
    $('prob').innerHTML = '<span class="empty-state">等待解码</span>'
    return
  }
  const row = p[active - 1]
  const ids = list(c.V).sort((a, b) => row[b] - row[a]).slice(0, 5)
  $('prob').innerHTML =
    '<div class="prob-head"><h2>第 ' + active + ' 步 · 候选概率 Top 5</h2>' + prefixText + '</div>' +
    bars(ids.map(i => row[i]), ids)
}

function invalidate() {
  stop()
  data = null
  step = 0
  focusStep = 0
  selected = 0
  for (const id of ['tokens', 'error', 'prob', 'heat', 'sample', 'att-stats']) {
    if ($(id)) $(id).textContent = ''
  }
}

function ready() {
  if (data) return true
  try {
    data = infer(parseInput($('seq').value))
    return true
  } catch (e) {
    $('error').textContent = e.message
    return false
  }
}

function setInput(v) {
  invalidate()
  $('seq').value = v
  if (v && ready()) draw()
}

$('tokens').onclick = $('tokens').onmouseover = e => {
  const tile = e && e.target && e.target.closest ? e.target.closest('[data-step]') : null
  if (!tile || !data) return
  const idx = +tile.dataset.step
  if (idx >= 1 && idx <= step && idx !== focusStep) {
    focusStep = idx
    draw()
  }
}

$('seq').oninput = invalidate
$('seq').onkeydown = e => { if (e.key === 'Enter') $('run').click() }
$('clear').onclick = () => setInput('')
$('random').onclick = () => setInput(list(9).map(() => 1 + Math.floor(Math.random() * 10)).join(' '))
$('example').onclick = () => setInput(defaultSeq)
$('run').onclick = () => { stop(); if (ready()) { step = 9; focusStep = 9; draw() } }
$('reset').onclick = () => { stop(); if (ready()) { step = 0; focusStep = 0; draw() } }
$('next').onclick = () => { stop(); if (ready()) { step = Math.min(step + 1, 9); focusStep = step; draw() } }
$('pause').onclick = stop
$('play').onclick = () => {
  stop()
  if (!ready()) return
  if (step === 9) step = 0
  focusStep = step
  draw()
  timer = setInterval(() => {
    step++
    focusStep = step
    draw()
    if (step === 9) stop()
  }, 600)
}
$('view').onclick = () => {
  if (ready()) {
    const active = focusStep > 0 && focusStep <= step ? focusStep : step
    selected = Math.max(0, active - 1)
    location.hash = 'attention'
  }
}

list(c.N).forEach(i => $('layer').add(new Option('第 ' + (i + 1) + ' 层', i)))
$('layer').value = c.N - 1
$('head').add(new Option('全部头均值', 'avg'))
list(c.h).forEach(i => $('head').add(new Option('头 ' + (i + 1), i)))

function heat() {
  const { x, y, att } = data
  const t = $('type').value
  const h = $('head').value
  const A = att[t][$('layer').value]
  const m = h === 'avg'
    ? A[0].map((row, i) => row.map((_, j) => A.reduce((s, a) => s + a[i][j], 0) / A.length))
    : A[h]
  const labels = a => ['S', ...a.map(String)]
  const src = labels(x)
  const prefix = labels(y.slice(0, -1))
  const q = t === 'enc' ? src : prefix
  const k = t === 'dec' ? prefix : src
  const grid = $('heat')

  document.querySelectorAll('#att-tabs [data-t]').forEach(btn => {
    btn.classList.toggle('active', btn.dataset.t === t)
  })

  $('sample').textContent = x.join(' ')

  grid.style.gridTemplateColumns = '36px repeat(' + k.length + ', minmax(0, 1fr))'
  grid.innerHTML = '<span class="corner"></span>' + k.map(v => '<span class="axis">' + v + '</span>').join('')
  selected = Math.min(selected, q.length - 1)

  function select(i) {
    selected = i
    grid.querySelectorAll('button').forEach(el => el.classList.toggle('selected', +el.dataset.r === i))
    const valid = list(k.length).filter(j => !(t === 'dec' && j > i))
    const bestJ = valid.reduce((a, b) => (m[i][b] > m[i][a] ? b : a), valid[0])
    const modeNote = { cross: '跨层对齐', dec: '屏蔽未来位', enc: '双向全局' }[t]
    $('att-stats').innerHTML = [
      [t === 'enc' ? '当前位置' : '当前预测', t === 'enc' ? q[i] : String(y[i]), false],
      ['最关注位', k[bestJ], true],
      ['注意力机制', modeNote, false]
    ].map(([a, b, acc]) => '<div class="stat"><span>' + a + '</span><b' + (acc ? ' class="accent"' : '') + '>' + b + '</b></div>').join('')
  }

  m.forEach((row, i) => {
    grid.insertAdjacentHTML('beforeend', '<span class="row-axis">' + q[i] + '</span>')
    row.forEach((v, j) => {
      const el = document.createElement('button')
      const masked = t === 'dec' && j > i
      el.dataset.r = i
      el.dataset.c = j
      el.title = q[i] + ' → ' + k[j] + (masked ? ' · 屏蔽' : '')
      el.setAttribute('aria-label', el.title)
      if (masked) {
        el.className = 'mask'
      } else {
        el.style.background = color(v)
        el.style.color = v > 0.52 ? '#ffffff' : '#1e293b'
      }
      el.textContent = masked ? '×' : ($('values').checked ? v.toFixed(2) : '')
      el.onfocus = el.onmouseenter = () => {
        grid.querySelectorAll('button').forEach(a => a.classList.toggle('glow', +a.dataset.r === i || +a.dataset.c === j))
      }
      el.onclick = () => { el.onfocus(); select(i) }
      grid.append(el)
    })
  })

  select(selected)
}

$('att-tabs').onclick = e => {
  const btn = e && e.target && e.target.closest ? e.target.closest('[data-t]') : null
  if (!btn) return
  $('type').value = btn.dataset.t
  selected = 0
  heat()
}

for (const id of ['type', 'layer', 'head', 'values']) {
  $(id).onchange = () => { selected = 0; heat() }
}

function route() {
  stop()
  stopTrain()
  const id = ['train', 'infer', 'attention', 'mindspore'].includes(location.hash.slice(1)) ? location.hash.slice(1) : 'overview'
  if (id === 'attention' && !ready()) {
    location.hash = 'infer'
    return
  }
  document.querySelectorAll('main>section').forEach(s => s.hidden = s.id !== id)
  document.querySelectorAll('.tabs a').forEach(a => a.classList.toggle('active', a.hash === '#' + id))
  if (id === 'attention') heat()
  if (id === 'infer' && ready()) {
    if (!step) { step = 9; focusStep = 5 }
    draw()
  }
  window.scrollTo(0, 0)
}

window.onhashchange = route
route()
