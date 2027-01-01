import { city, lerp, clamp, soft } from './city.js';
const $ = (s) => document.querySelector(s), root = document.documentElement, canvas = $('#city');
const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;

// Language: Arabic first, English by the button or ?lang=en
function speak(lang) {
  root.lang = lang; root.dir = lang === 'ar' ? 'rtl' : 'ltr';
  document.title = lang === 'ar' ? 'Functional Pressure Analyzer | تحميل الأداة' : 'Functional Pressure Analyzer | Download';
  $('#lang').textContent = lang === 'ar' ? 'English' : 'العربية'; $('#lang').lang = lang === 'ar' ? 'en' : 'ar';
  try { localStorage.fpaLang = lang; } catch {}
  wake();
}
let saved; try { saved = localStorage.fpaLang; } catch {}
const asked = new URLSearchParams(location.search).get('lang') || saved;

// One view of the city for each part of the page. shift moves the city away from the words.
const VIEWS = {
  hero:  { x: 1.9, y: -.7, far: 11.5, turn: -.55, tilt: .60, side: .40, low: -.30, rise: 1, plan: 0, zone: 0, dim: 0 },
  layer: { x: .3, y: .9, far: 24, turn: 0, tilt: 1.25, side: .42, low: -.52, rise: 0, plan: 1, zone: 0, dim: 0 },
  build: { x: 3.1, y: -2.1, far: 5.4, turn: -.95, tilt: .36, side: .34, low: -.34, rise: 1, plan: 0, zone: 0, dim: 0 },
  zone:  { x: 1.3, y: .3, far: 17.5, turn: -.12, tilt: .92, side: .42, low: -.36, rise: 1, plan: 0, zone: 1, dim: 0 },
  get:   { x: 1.3, y: .3, far: 13, turn: .35, tilt: .62, side: 0, low: 0, rise: 1, plan: 0, zone: 1, dim: .9 }
};
const parts = [...document.querySelectorAll('[data-view]')];
let scene, now, turn = 0, intro = calm ? 1 : 0, last = 0, awake = false, quality = 1, slow = 0, share = 1;
const homes = [];                                                   // how far each file of homes has risen

function aim() {
  const mid = scrollY + innerHeight / 2, at = parts.map(p => { const r = p.getBoundingClientRect(); return r.top + scrollY + Math.min(r.height, innerHeight) / 2; });
  let i = 0; while (i < at.length - 2 && mid > at[i + 1]) i++;
  const t = soft(clamp((clamp((mid - at[i]) / (at[i + 1] - at[i])) - .12) / .76)), a = VIEWS[parts[i].dataset.view], b = VIEWS[parts[i + 1].dataset.view];
  const s = {}; for (const k in a) s[k] = lerp(a[k], b[k], t);
  const tall = innerWidth < 800, away = root.dir === 'rtl' ? -1 : 1;
  s.shiftX = tall ? 0 : s.side * away; s.shiftY = tall ? s.low : -.04;
  if (tall) s.far *= clamp(1.45 * (.56 / (innerWidth / innerHeight)) ** .5, 1.2, 1.8);
  return s;
}
function frame(time) {
  const dt = Math.min(time - last, 60) / 1000; if (last && time - last < 200) { slow = slow * .9 + (time - last) * .1; } last = time;
  const goal = aim(); if (!now) now = { ...goal };
  const k = calm ? 1 : 1 - Math.exp(-dt * 6); let moving = 0;
  for (const n in goal) { const d = goal[n] - now[n]; now[n] += d * k; moving = Math.max(moving, Math.abs(d)); }
  if (intro < 1) { intro = Math.min(1, intro + dt / 3.4); moving = 1; }
  homes.forEach((h, i) => { if (h < 1 && intro > .5) { homes[i] = calm ? 1 : Math.min(1, h + dt / 2.6); moving = 1; } });
  if (slow > 30 && intro >= 1) { if (share > .3) share -= .25; else if (quality > .5) quality -= .15; slow = 16; }     // a slow computer: fewer homes, then fewer pixels
  const px = Math.min(devicePixelRatio || 1, innerWidth < 800 ? 1.75 : 1.5) * quality;
  scene.size(Math.round(innerWidth * px), Math.round(canvas.clientHeight * px));
  scene.draw({ ...now, turn: now.turn + turn, rise: now.rise * soft(intro), far: now.far * (1 + .22 * (1 - soft(intro))), time: 0, homes: homes.map(soft), share: [innerWidth < 800 ? .6 : 1, share] });
  if (moving > .0008) requestAnimationFrame(frame); else { awake = false; last = 0; }
}
function wake() { if (scene && !awake) { awake = true; last = 0; requestAnimationFrame(frame); } }

speak(asked === 'en' ? 'en' : 'ar');
$('#lang').onclick = () => speak(root.lang === 'ar' ? 'en' : 'ar');
addEventListener('scroll', () => { root.classList.toggle('past', scrollY > innerHeight * .7); wake(); }, { passive: true });
addEventListener('resize', wake);
// Drag sideways to turn the city
let held = null;
addEventListener('pointerdown', e => { if (e.button === 0 && !e.target.closest('a,button,details,p,h1,h2,dl,ol,header,footer')) held = e.clientX; });
addEventListener('pointermove', e => { if (held === null) return; turn += (held - e.clientX) * .004; held = e.clientX; root.classList.add('held'); wake(); });
for (const n of ['pointerup', 'pointercancel']) addEventListener(n, () => { held = null; root.classList.remove('held'); });

async function rest() {                                            // the homes come after the first view stands
  for (const file of innerWidth < 800 || navigator.connection?.saveData ? ['homes-1.bin'] : ['homes-1.bin', 'homes-2.bin']) { await scene.more(file); homes.push(0); wake(); }
}
city(canvas).then(s => { scene = s; root.classList.add('live'); canvas.addEventListener('webglcontextlost', () => root.classList.remove('live')); wake(); rest().catch(e => console.warn('Homes are not shown:', e.message)); })
  .catch(e => { console.warn('The city is shown as a picture:', e.message); });
if (location.hash === '#test') window.fpa = { views: VIEWS, still: () => !awake && homes.length >= (innerWidth < 800 ? 1 : 2) && homes.every(h => h >= 1), get now() { return now; } };
