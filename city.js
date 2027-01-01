// The city of the page: all buildings, heights, jobs and pressure zones of the San Francisco run. Plain WebGL 2.
// Buildings with jobs come first. The homes and others follow in files of their own, so the page is there at once.
const HEAD = `#version 300 es
precision highp float; precision highp int;
uniform mat4 uView; uniform vec3 uEye; uniform float uRise, uPlan, uZone, uDim, uTime;
uniform sampler2D tLand, tGround, tBuilt, tHeat, tZone; uniform float uFar;
const float SIZE = 15.488, UP = 1.9; const vec3 ROOM = vec3(.040, .026, .046);
vec3 ramp(float v) {
  vec3 a = vec3(.13, .055, .075), b = vec3(.62, .19, .07), c = vec3(1.05, .50, .16), d = vec3(1.3, .84, .46);
  return v < .35 ? mix(a, b, v / .35) : v < .7 ? mix(b, c, (v - .35) / .35) : mix(c, d, (v - .7) / .3);
}
float inside(vec2 p) { return (texture(tZone, p / SIZE + .5).r - .5) * 1200.; }   // metres into a pressure zone
vec3 air(vec3 c, vec3 w) { float d = length(w - uEye); return mix(ROOM, c, exp(-pow(d / (uFar * 1.45 + 5.), 4.))); }
`;
const SHADERS = {
  town: [HEAD + `
in vec2 aAt; in vec4 aIs; out vec3 vAt; out float vJobs, vHigh, vNear;
void main() {
  float up = clamp((uRise * 1.35 - aIs.w) / .35, 0., 1.); up = 1. - pow(1. - up, 3.);
  vHigh = aIs.y * 255. * 1.3 * .001 * UP * up; vJobs = aIs.z; vNear = up;
  vAt = vec3(aAt.x * 16.38375 - SIZE / 2., aIs.x * 255. * vHigh, aAt.y * 16.38375 - SIZE / 2.);
  gl_Position = uView * vec4(vAt, 1.);
}`, HEAD + `
in vec3 vAt; in float vJobs, vHigh, vNear; out vec4 o;
float hash(vec3 p) { return fract(sin(dot(p, vec3(12.9898, 78.233, 37.719))) * 43758.5453); }
void main() {
  if (vNear < .004) discard;
  vec3 n = normalize(cross(dFdx(vAt), dFdy(vAt))); if (dot(n, uEye - vAt) < 0.) n = -n;
  float roof = smoothstep(.6, .9, n.y), z = clamp(vAt.y / max(vHigh, .001), 0., 1.);
  float lit = step(.01, vJobs);                                                   // nobody works there: no light
  vec3 lamp = ramp(vJobs);
  float side = .55 + .45 * dot(n, normalize(vec3(.55, .2, .75)));
  float floors = vAt.y / (.0042 * UP), along = dot(vAt.xz, normalize(vec2(-n.z, n.x) + 1e-5)) / .0055;
  float fine = clamp(1.6 - 2.2 * max(fwidth(floors), fwidth(along)), 0., 1.);
  vec2 cell = vec2(floor(floors), floor(along)), f = fract(vec2(floors, along));
  float pane = step(.24, f.x) * step(.2, f.y) * (.25 + 1.25 * step(.38, hash(vec3(cell, floor(vJobs * 255.)))));
  float wall = mix(.72, pane, fine);
  vec3 c = mix(lamp * wall * side * mix(1.25, .7, z), lamp * (.34 + .5 * vJobs) + vec3(.010, .011, .020), roof);
  c += lamp * .5 * roof * smoothstep(.72, 1., vJobs);
  c = mix(vec3(.150, .128, .186) * mix(side * mix(.55, 1.1, z), 1.12, roof), c, lit);
  float zone = smoothstep(-20., 40., inside(vAt.xz));
  c *= mix(1., mix(.20, 1.32, zone), uZone);
  c *= mix(1., .3, uDim);
  o = vec4(air(c, vAt), 1.);
}`],
  floor: [HEAD + `
in vec2 aAt; out vec3 vAt;
void main() { vAt = vec3(aAt.x, 0., aAt.y); gl_Position = uView * vec4(vAt, 1.); }`, HEAD + `
in vec3 vAt; out vec4 o;
void main() {
  vec2 q = vAt.xz / SIZE + .5; vec3 c = ROOM;
  if (all(greaterThan(q, vec2(0.))) && all(lessThan(q, vec2(1.)))) {
    float land = texture(tGround, q).r, heat = texture(tHeat, q).r, built = texture(tBuilt, q).r;
    vec3 plan = texture(tLand, q).rgb; plan = -log(1. - plan * .94) / 1.28;
    float up = clamp(uRise * 1.35, 0., 1.);
    vec3 night = vec3(.066, .048, .076) + vec3(.050, .034, .044) * built + ramp(heat) * heat * heat * .30 * up;
    float d = inside(vAt.xz);
    vec3 warm = night * mix(1., .55, uZone) + ramp(.25 + heat * .6) * smoothstep(-10., 60., d) * .30 * uZone;
    c = mix(ROOM, mix(warm, plan, uPlan), land);
    float w = max(9., fwidth(d) * 1.1);
    c += (vec3(1., .80, .48) * smoothstep(w, 0., abs(d)) * 1.3 + vec3(1., .45, .14) * exp(-abs(d) / 85.) * .55) * uZone;
    c = mix(ROOM, c, smoothstep(0., .02, min(min(q.x, q.y), min(1. - q.x, 1. - q.y))));
    c = mix(c, ROOM, .65 * uDim);
  }
  o = vec4(air(c, vAt), 1.);
}`]
};
const FLAT = `#version 300 es
in vec2 aAt; out vec2 q; void main() { q = aAt * .5 + .5; gl_Position = vec4(aAt, 0., 1.); }`;
const SPREAD = `#version 300 es
precision highp float; in vec2 q; out vec4 o; uniform sampler2D tA; uniform vec2 uStep; uniform float uCut;
void main() { vec3 s = vec3(0.); float t = 0.;
  for (int i = -6; i <= 6; i++) { float w = exp(-float(i * i) / 14.); vec3 c = texture(tA, q + uStep * float(i)).rgb;
    s += w * mix(c, c * smoothstep(.34, .85, max(c.r, c.g)), uCut); t += w; }
  o = vec4(s / t, 1.); }`;
const LAST = `#version 300 es
precision highp float; in vec2 q; out vec4 o; uniform sampler2D tA, tB, tC; uniform float uTime;
float hash(vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }
void main() { vec3 c = texture(tA, q).rgb + texture(tB, q).rgb * .55 + texture(tC, q).rgb * .75;
  c = 1. - exp(-c * 1.28); vec2 d = q - .5; c *= 1. - dot(d, d) * .75;
  c += (hash(gl_FragCoord.xy + fract(uTime) * 61.) - .5) * .016; o = vec4(c, 1.); }`;

const lerp = (a, b, t) => a + (b - a) * t, clamp = (v, a = 0, b = 1) => Math.min(b, Math.max(a, v)), soft = t => t * t * (3 - 2 * t);
const sub = (a, b) => a.map((v, i) => v - b[i]), dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const unit = a => { const l = Math.hypot(...a); return a.map(v => v / l); };

function lens(eye, at, fov, aspect, shiftX, shiftY) {
  const f = unit(sub(at, eye)), r = unit(cross(f, [0, 1, 0])), u = cross(r, f), k = 1 / Math.tan(fov / 2), n = .05, z = 90;
  const v = [[...r, -dot(r, eye)], [...u, -dot(u, eye)], [...f.map(x => -x), dot(f, eye)]];
  const p = [v[0].map((x, i) => x * k / aspect - shiftX * v[2][i]), v[1].map((x, i) => x * k - shiftY * v[2][i]),
    v[2].map((x, i) => x * (z + n) / (n - z) + (i === 3 ? 2 * z * n / (n - z) : 0)), v[2].map(x => -x)];
  return new Float32Array([0, 1, 2, 3].flatMap(c => p.map(row => row[c])));
}

async function buildings(url) {
  const zip = await fetch(url).then(r => { if (!r.ok) throw Error(r.status); return r.arrayBuffer(); });
  const head = new Uint8Array(zip, 0, 2);                       // some servers unpack .gz files by themselves
  const raw = head[0] === 31 && head[1] === 139 ? await new Response(new Blob([zip]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer() : zip;
  const [n, corners, triangles] = new Uint32Array(raw, 0, 3); let p = 12;
  const take = (T, k) => { const a = new T(raw.slice(p, p + k * T.BYTES_PER_ELEMENT)); p += a.byteLength; return a; };
  const fx = take(Uint16Array, n), fy = take(Uint16Array, n), dx = take(Int16Array, corners - n), dy = take(Int16Array, corners - n);
  const count = take(Uint8Array, n), roofs = take(Uint8Array, n), high = take(Uint8Array, n), jobs = take(Uint8Array, n), order = take(Uint8Array, n), tri = take(Uint8Array, triangles * 3);
  const at = new Uint16Array(corners * 8), is = new Uint8Array(at.buffer), index = new Uint32Array(corners * 6 + triangles * 3), ends = new Uint32Array(n);
  let v = 0, s = 0, t = 0, k = 0;
  for (let i = 0; i < n; i++) {
    let x = fx[i], y = fy[i]; const c = count[i], first = v;
    for (let j = 0; j < c; j++) {
      if (j) { x += dx[s]; y += dy[s++]; }
      for (let top = 0; top < 2; top++, v++) { at[v * 4] = x; at[v * 4 + 1] = y; is.set([top, high[i], jobs[i], order[i]], v * 8 + 4); }
      const a = first + j * 2, b = first + (j + 1) % c * 2; index.set([a, b, b + 1, a, b + 1, a + 1], k); k += 6;
    }
    for (let j = 0; j < roofs[i] * 3; j++) index[k++] = first + tri[t++] * 2 + 1;
    ends[i] = k;
  }
  return { at, index, ends };
}

const picture = (url) => new Promise((yes, no) => { const i = new Image(); i.onload = () => yes(i); i.onerror = no; i.src = url; });

export async function city(canvas, base = '') {
  const gl = canvas.getContext('webgl2', { antialias: false, alpha: false, powerPreference: 'high-performance' });
  if (!gl) throw Error('no WebGL 2');
  const [land, ground, built, heat, zone, jobs] = await Promise.all([...['land', 'ground', 'built', 'heat', 'zone'].map(n => picture(base + n + '.webp')), buildings(base + 'city.bin')]);
  const program = (vs, fs) => {
    const p = gl.createProgram();
    for (const [type, text] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) { const s = gl.createShader(type); gl.shaderSource(s, text); gl.compileShader(s); gl.attachShader(p, s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(s)); }
    gl.bindAttribLocation(p, 0, 'aAt'); gl.bindAttribLocation(p, 1, 'aIs'); gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(p));
    const u = {}; for (let i = 0; i < gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i++) { const n = gl.getActiveUniform(p, i).name; u[n] = gl.getUniformLocation(p, n); }
    return { p, u };
  };
  const P = { town: program(...SHADERS.town), floor: program(...SHADERS.floor), spread: program(FLAT, SPREAD), last: program(FLAT, LAST) };
  const wide = gl.getExtension('EXT_texture_filter_anisotropic');
  const maps = [land, ground, built, heat, zone].map((img, i) => { const t = gl.createTexture(); gl.activeTexture(gl.TEXTURE0 + i); gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img); gl.generateMipmap(gl.TEXTURE_2D); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    for (const w of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, w, gl.CLAMP_TO_EDGE);
    if (wide) gl.texParameterf(gl.TEXTURE_2D, wide.TEXTURE_MAX_ANISOTROPY_EXT, 8); return t; });
  const shape = (data, index, parts) => { const a = gl.createVertexArray(); gl.bindVertexArray(a); gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
    for (const [i, n, type, norm, stride, off] of parts) { gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, n, type, norm, stride, off); }
    if (index) { gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, index, gl.STATIC_DRAW); } return a; };
  const solid = (b) => ({ ends: b.ends, body: shape(b.at, b.index, [[0, 2, gl.UNSIGNED_SHORT, true, 8, 0], [1, 4, gl.UNSIGNED_BYTE, true, 8, 4]]) });
  const town = [solid(jobs)];
  const plane = shape(new Float32Array([-60, -60, 60, -60, -60, 60, 60, 60]), null, [[0, 2, gl.FLOAT, false, 0, 0]]);
  const sheet = shape(new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), null, [[0, 2, gl.FLOAT, false, 0, 0]]);

  let W = 0, H = 0, scene, targets = [];
  const target = (w, h) => { const t = gl.createTexture(), f = gl.createFramebuffer(); gl.activeTexture(gl.TEXTURE8); gl.bindTexture(gl.TEXTURE_2D, t); gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA8, w, h);
    for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
    gl.bindFramebuffer(gl.FRAMEBUFFER, f); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0); return { t, f, w, h }; };
  function size(w, h) {
    if (w === W && h === H) return; W = canvas.width = w; H = canvas.height = h;
    for (const t of targets) { gl.deleteTexture(t.t); gl.deleteFramebuffer(t.f); } if (scene) { scene.r.forEach(r => gl.deleteRenderbuffer(r)); gl.deleteFramebuffer(scene.f); }
    const q = (k) => [Math.max(2, w / k | 0), Math.max(2, h / k | 0)];
    targets = [target(w, h), target(...q(4)), target(...q(4)), target(...q(12)), target(...q(12))];
    scene = { f: gl.createFramebuffer(), r: [gl.createRenderbuffer(), gl.createRenderbuffer()] }; gl.bindFramebuffer(gl.FRAMEBUFFER, scene.f);
    const n = Math.min(4, gl.getParameter(gl.MAX_SAMPLES));
    [[gl.RGBA8, gl.COLOR_ATTACHMENT0], [gl.DEPTH_COMPONENT24, gl.DEPTH_ATTACHMENT]].forEach(([k, a], i) => { gl.bindRenderbuffer(gl.RENDERBUFFER, scene.r[i]);
      gl.renderbufferStorageMultisample(gl.RENDERBUFFER, n, k, w, h); gl.framebufferRenderbuffer(gl.FRAMEBUFFER, a, gl.RENDERBUFFER, scene.r[i]); });
  }
  function pass(p, from, to, set) { gl.useProgram(p.p); gl.bindFramebuffer(gl.FRAMEBUFFER, to ? to.f : null); gl.viewport(0, 0, to ? to.w : W, to ? to.h : H);
    from.forEach((t, i) => { gl.activeTexture(gl.TEXTURE8 + i); gl.bindTexture(gl.TEXTURE_2D, t.t); gl.uniform1i(p.u['t' + 'ABC'[i]], 8 + i); }); set(p.u); gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4); }

  const more = async (url) => { town.push(solid(await buildings(url))); };     // homes and others

  function draw(s) {              // s: x, y (km from the middle), far, turn, tilt, shiftX, shiftY, rise, homes, plan, zone, dim, time, share
    const eye = [s.x + s.far * Math.sin(s.turn) * Math.cos(s.tilt), s.far * Math.sin(s.tilt), s.y + s.far * Math.cos(s.turn) * Math.cos(s.tilt)];
    const view = lens(eye, [s.x, 0, s.y], .60, W / H, s.shiftX, s.shiftY);
    gl.bindFramebuffer(gl.FRAMEBUFFER, scene.f); gl.viewport(0, 0, W, H); gl.enable(gl.DEPTH_TEST); gl.clearColor(.040, .026, .046, 1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    maps.forEach((t, i) => { gl.activeTexture(gl.TEXTURE0 + i); gl.bindTexture(gl.TEXTURE_2D, t); });
    for (const k of ['town', 'floor']) {
      const { p, u } = P[k]; if (k === 'town' && s.rise <= 0) continue; gl.useProgram(p); gl.uniformMatrix4fv(u.uView, false, view); gl.uniform3fv(u.uEye, eye);
      for (const [n, v] of [['uRise', s.rise], ['uPlan', s.plan], ['uZone', s.zone], ['uDim', s.dim], ['uFar', s.far]]) if (u[n]) gl.uniform1f(u[n], v);
      ['tLand', 'tGround', 'tBuilt', 'tHeat', 'tZone'].forEach((n, i) => u[n] && gl.uniform1i(u[n], i));
      if (k === 'town') town.forEach(({ body, ends }, i) => {
        const rise = i ? Math.min(s.rise, s.homes[i - 1] || 0) : s.rise, n = Math.min(ends.length, ends.length * (i ? s.share[1] : s.share[0]) | 0);
        if (rise <= 0 || !n) return; gl.uniform1f(u.uRise, rise); gl.bindVertexArray(body); gl.drawElements(gl.TRIANGLES, ends[n - 1], gl.UNSIGNED_INT, 0); });
      else { gl.bindVertexArray(plane); gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4); }
    }
    gl.disable(gl.DEPTH_TEST); gl.bindFramebuffer(gl.READ_FRAMEBUFFER, scene.f); gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, targets[0].f); gl.blitFramebuffer(0, 0, W, H, 0, 0, W, H, gl.COLOR_BUFFER_BIT, gl.NEAREST);
    gl.bindVertexArray(sheet); const [A, b, B, c, C] = targets, blur = (from, to, x, y, cut) => pass(P.spread, [from], to, u => { gl.uniform2f(u.uStep, x, y); gl.uniform1f(u.uCut, cut); });
    blur(A, b, 1 / b.w, 0, 1); blur(b, B, 0, 1 / b.h, 0); blur(B, c, 1 / c.w, 0, 0); blur(c, C, 0, 1 / c.h, 0);
    pass(P.last, [A, B, C], null, u => gl.uniform1f(u.uTime, s.time));
  }
  return { size, draw, more, gl, get count() { return town.map(t => t.ends.length); } };
}
export { lerp, clamp, soft };
