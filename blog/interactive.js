const ink = '#151515',
  secondary = '#606060'
const line = (x, y, u, v, color = ink, dash = '', width = 1.5) =>
  `<line x1="${x}" y1="${y}" x2="${u}" y2="${v}" stroke="${color}" stroke-width="${width}" stroke-dasharray="${dash}"/>`
const label = (x, y, text, color = ink) =>
  `<text x="${x}" y="${y}" fill="${color}" text-anchor="middle">${text}</text>`
const arrow = (x, y, angle, color) =>
  `<g transform="translate(${x} ${y}) rotate(${angle})" fill="${color}">${line(0, 0, 0, -84, color, color === ink ? '' : '5 3', 2)}<path d="M0 -94 L-6 -80 H6Z"/></g>`

function diagram(i, v) {
  switch (i) {
    case 0:
      return (
        line(15, 66, 275, 66, ink, '4 4') +
        line(15, 66, 106, 66, ink, '', 4) +
        line(184, 66 + v, 275, 66 + v, secondary, '', 4) +
        line(245, 66, 245, 66 + v) +
        '<rect x="106" y="22" width="78" height="106" fill="#eee"/>' +
        label(145, 78, 'Object') +
        label(60, 50, 'Edge', ink) +
        label(230, 121, 'Continuation', secondary)
      )
    case 1:
      return (
        line(14, 128, 276, 128) +
        '<path fill="#eee" d="M42 128V69H101V128 M188 128V94H246V128"/>' +
        line(16, 58, 274, 58, ink, '4 4') +
        line(20, 128, 20, 58, ink) +
        line(271, 128, 271, 128 - 5 * v, secondary) +
        line(160, 128 - 5 * v, 276, 128 - 5 * v, secondary, '4 4') +
        label(72, 49, '1.4 m', ink) +
        label(215, 144, (v / 10).toFixed(1) + ' m', secondary) +
        label(71, 104, 'Counter') +
        label(217, 116, 'Chair')
      )
    case 2:
      return (
        '<path fill="#e6e6e6" d="M15 11L142 33V110L15 135Z"/><path fill="#f6f6f6" d="M142 33L275 11V135L142 110Z"/>' +
        line(142, 33, 142, 110, ink, '', 3) +
        line(142 + v, 33, 142 + v, 110, secondary, '5 3', 3) +
        label(71, 74, 'Visible seam', ink) +
        label(235, 74, 'Projection', secondary)
      )
    case 3:
      return (
        line(20, 119, 270, 119, ink, '', 3) +
        arrow(136, 119, -15, ink) +
        arrow(136, 119, v - 15, secondary) +
        label(64, 51, 'Depth', ink) +
        label(226, 36, 'Image', secondary) +
        label(145, 138, 'Surface')
      )
    case 4: {
      let grid = ''
      const inset = 64 * (1 - v / 100)
      for (let k = 0; k <= 6; k++)
        grid += line(
          30 + k * 38,
          131,
          30 + inset + k * (38 - inset / 3),
          15,
          ink,
        )
      for (let k = 0; k <= 4; k++) {
        const t = k / 4,
          s = t / (1 - ((1 - t) * inset) / 114)
        grid += line(
          30 + s * inset,
          131 - s * 116,
          258 - s * inset,
          131 - s * 116,
          ink,
        )
      }
      return grid
    }
  }
}

function autoMotion(element, controls, advance) {
  const toggle = document.createElement('button')
  toggle.className = 'motion'
  toggle.type = 'button'
  controls.append(toggle)
  const preference = matchMedia('(prefers-reduced-motion: reduce)')
  let playing, visible, previous, request
  function tick(now) {
    if (now - previous >= 40) {
      advance(Math.min(now - previous, 100) / 1000)
      previous = now
    }
    request = requestAnimationFrame(tick)
  }
  function sync() {
    cancelAnimationFrame(request)
    toggle.textContent = playing ? 'Pause' : 'Play'
    if (visible && playing && !document.hidden) {
      previous = performance.now()
      request = requestAnimationFrame(tick)
    }
  }
  function set(value) {
    playing = value
    sync()
  }
  toggle.onclick = () => set(!playing)
  preference.addEventListener('change', () => set(!preference.matches))
  document.addEventListener('visibilitychange', sync)
  new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting
    sync()
  }).observe(element)
  set(!preference.matches)
  return () => set(false)
}

document.querySelectorAll('.rule').forEach((figure, i) => {
  const input = figure.querySelector('input')
  function update() {
    const v = Number(input.value)
    const value = [
      v + ' px',
      (v / 10).toFixed(1) + ' m',
      v + ' px',
      v + '°',
      v + '%',
    ][i]
    figure.querySelector('output').value = value
    input.setAttribute('aria-valuetext', value)
    figure.querySelector('svg').innerHTML = diagram(i, v)
  }
  const min = Number(input.min)
  const span = input.max - min
  let phase = Math.acos(1 - (2 * (input.value - min)) / span)
  const pause = autoMotion(figure, input.closest('div'), (dt) => {
    phase += (dt * 2 * Math.PI) / (7 + i * 0.55)
    const value = Math.round(min + (span * (1 - Math.cos(phase))) / 2)
    if (value !== Number(input.value)) {
      input.value = value
      update()
    }
  })
  input.onpointerdown = pause
  input.oninput = () => {
    pause()
    phase = Math.acos(1 - (2 * (input.value - min)) / span)
    update()
  }
  update()
})

const canvas = document.querySelector('.viewer canvas')
const ctx = canvas.getContext('2d')
const scene = document.querySelector('#scene')
const buttons = document.querySelectorAll('.tools button')
const photo = document.querySelector('.views img')
let yaw,
  pitch,
  zoom,
  panX,
  panY,
  points,
  colors,
  drag,
  pan = false,
  frame
let pixels, zBuffer, offsetX, offsetY, fit

function render() {
  const w = canvas.width,
    h = canvas.height
  const cy = Math.cos(yaw),
    sy = Math.sin(yaw),
    cp = Math.cos(pitch),
    sp = Math.sin(pitch)
  const scale = h * zoom * fit
  const r = Math.max(1, Math.round((h * zoom) / 420))
  pixels.fill(0xffffffff)
  zBuffer.fill(Infinity)
  for (let i = 0, j = 0; i < points.length; i += 3, j++) {
    const x = points[i],
      y = points[i + 1],
      z = points[i + 2]
    const depth = cy * z - sy * x
    const u = Math.round(w * (0.5 + panX) + scale * (cy * x + sy * z - offsetX))
    const v = Math.round(
      h * (0.5 + panY) + scale * (cp * y - sp * depth - offsetY),
    )
    if (u < r || u >= w - r || v < r || v >= h - r) continue
    const d = sp * y + cp * depth
    for (let b = -r; b <= r; b++)
      for (let a = -r; a <= r; a++) {
        const k = (v + b) * w + u + a
        if (d < zBuffer[k]) {
          zBuffer[k] = d
          pixels[k] = colors[j]
        }
      }
  }
  ctx.putImageData(frame, 0, 0)
}
function reset(topView = false) {
  yaw = topView ? 0 : -0.5
  pitch = topView ? Math.PI / 2 : 0.32
  zoom = 1
  panX = panY = 0
  const cy = Math.cos(yaw),
    sy = Math.sin(yaw),
    cp = Math.cos(pitch),
    sp = Math.sin(pitch)
  let left = Infinity,
    right = -Infinity,
    top = Infinity,
    bottom = -Infinity
  for (let i = 0; i < points.length; i += 3) {
    const x = points[i],
      y = points[i + 1],
      z = points[i + 2]
    const u = cy * x + sy * z,
      v = cp * y - sp * (cy * z - sy * x)
    left = Math.min(left, u)
    right = Math.max(right, u)
    top = Math.min(top, v)
    bottom = Math.max(bottom, v)
  }
  offsetX = (right + left) / 2
  offsetY = (bottom + top) / 2
  fit = 0.88 / Math.max((right - left) / 1.2, bottom - top)
  render()
}
function changeScene() {
  const n = scene.selectedIndex
  photo.src = 'figures/c0247_' + ['real', 'dalle3', 'flux'][n] + '.jpg'
  const raw = Uint8Array.from(atob(clouds[n]), (s) => s.charCodeAt(0))
  const view = new DataView(raw.buffer)
  points = new Int16Array(raw.length / 3)
  colors = new Uint32Array(raw.length / 9)
  for (let i = 0, j = 0; i < raw.length; i += 9, j++) {
    for (let k = 0; k < 3; k++)
      points[j * 3 + k] = view.getInt16(i + k * 2, true)
    colors[j] = 0xff000000 | raw[i + 6] | (raw[i + 7] << 8) | (raw[i + 8] << 16)
  }
  reset()
}
function resize() {
  canvas.width = Math.round(canvas.clientWidth * Math.min(devicePixelRatio, 2))
  canvas.height = Math.round(canvas.width / 1.2)
  frame = ctx.createImageData(canvas.width, canvas.height)
  pixels = new Uint32Array(frame.data.buffer)
  zBuffer = new Float32Array(pixels.length)
  if (points) render()
}
function magnify(factor) {
  zoom = Math.max(0.4, Math.min(4, zoom * factor))
  render()
}
function move(dx, dy, translate) {
  if (translate) {
    panX += dx
    panY += dy
  } else {
    yaw -= dx * 4
    pitch += dy * 4
  }
  render()
}
function mode(p) {
  pan = p
  buttons[0].setAttribute('aria-pressed', !p)
  buttons[1].setAttribute('aria-pressed', p)
}
buttons[0].onclick = () => mode(false)
buttons[1].onclick = () => mode(true)
buttons[2].onclick = () => magnify(0.8)
buttons[3].onclick = () => magnify(1.25)
buttons[4].onclick = () => reset(true)
buttons[5].onclick = () => {
  mode(false)
  reset()
}
canvas.onpointerdown = (e) => {
  canvas.setPointerCapture(e.pointerId)
  drag = e
}
canvas.onpointermove = (e) => {
  if (!drag || drag.pointerId !== e.pointerId) return
  move(
    (e.clientX - drag.clientX) / canvas.clientWidth,
    (e.clientY - drag.clientY) / canvas.clientHeight,
    pan || e.shiftKey,
  )
  drag = e
}
canvas.onlostpointercapture = () => {
  drag = null
}
canvas.onkeydown = (e) => {
  const keys = {
    ArrowLeft: [-1, 0],
    ArrowRight: [1, 0],
    ArrowUp: [0, -1],
    ArrowDown: [0, 1],
  }
  if (keys[e.key]) {
    e.preventDefault()
    const [x, y] = keys[e.key]
    move(x * 0.04, y * 0.04, pan || e.shiftKey)
  } else if (['+', '=', '-'].includes(e.key))
    magnify(e.key === '-' ? 0.8 : 1.25)
}
scene.onchange = changeScene
resize()
changeScene()
const preview = document.querySelector('#cloud-preview')
if (preview) {
  const context = preview.getContext('2d')
  context.drawImage(canvas, (canvas.width - canvas.height) / 2, 0,
    canvas.height, canvas.height, 0, 0, preview.width, preview.height)
  const image = context.getImageData(0, 0, preview.width, preview.height)
  const data = image.data
  for (let i = 0; i < data.length; i += 4) {
    const gray = Math.round((data[i] + data[i + 1] + data[i + 2]) / 3)
    data[i] = data[i + 1] = data[i + 2] = gray
  }
  context.putImageData(image, 0, 0)
}
new ResizeObserver(resize).observe(canvas)

let orbit = 0
const pauseOrbit = autoMotion(
  canvas,
  document.querySelector('.tools'),
  (dt) => {
    const next = orbit + dt * 0.39
    yaw += 0.46 * (Math.sin(next) - Math.sin(orbit))
    pitch += 0.09 * (Math.sin(next * 2) - Math.sin(orbit * 2))
    orbit = next
    render()
  },
)
canvas.addEventListener('pointerdown', pauseOrbit)
canvas.addEventListener('keydown', pauseOrbit)
buttons.forEach((button) => button.addEventListener('click', pauseOrbit))
scene.addEventListener('change', () => {
  orbit = 0
})
