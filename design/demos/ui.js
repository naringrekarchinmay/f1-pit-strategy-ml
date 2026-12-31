/* Race replay state and charts shared by the demos. Charts take their colours from CSS variables. */
window.UI = (() => {
  const $ = s => document.querySelector(s), NAME = { S: 'Soft', M: 'Medium', H: 'Hard', I: 'Intermediate', U: 'Unknown' };
  const css = document.createElement('style');
  css.textContent = `.chart{position:relative;touch-action:pan-y;user-select:none;-webkit-user-select:none}.chart .band{stroke:var(--edge,none)}.tk{display:inline-flex;gap:6px 16px;flex-wrap:wrap}.tk span{display:inline-flex;align-items:center;gap:7px}.tk span::before{content:'';width:20px;height:8px;background:var(--t);outline:1px solid var(--edge,transparent)}a.sb{color:inherit;text-decoration:none}a.sb span{text-decoration:underline;text-underline-offset:3px;font-weight:700}a.sb:hover b{filter:brightness(1.2)}.chart svg{display:block;width:100%;height:100%;overflow:visible}.chart text{font:500 13px var(--body);fill:var(--mute)}
.chart .grid{stroke:var(--line)}.chart .dash{stroke:var(--mute);stroke-dasharray:4 5}.chart .main{fill:none;stroke:var(--accent);stroke-width:3;stroke-linejoin:round;stroke-linecap:round}
.chart .pit{stroke:var(--ink);stroke-width:2}.chart .pitl{fill:var(--ink);font-weight:700}.chart .now{stroke:var(--ink);stroke-width:1.5}.chart .dot{fill:var(--ink);stroke:var(--ground);stroke-width:3}.seek{cursor:ew-resize}`;
  document.head.append(css);

  function scoreChart(host, race, d, seek) {
    const W = host.clientWidth, H = host.clientHeight, L = 34, R = 10, TP = 24, B = 40;
    const x = l => L + (l - 1) / (race.laps - 1) * (W - L - R), y = v => TP + (1 - v / 100) * (H - TP - B);
    let path = '', prev = -9, bands = '', from = 0;
    d.lap.forEach((l, i) => { path += (l === prev + 1 ? 'L' : 'M') + x(l).toFixed(1) + ' ' + y(d.score[i]).toFixed(1); prev = l;
      if (i === d.lap.length - 1 || d.tyre[i + 1] !== d.tyre[i] || d.pit.includes(l)) { bands += `<rect x="${x(d.lap[from])}" y="${H - B + 8}" width="${Math.max(x(l) - x(d.lap[from]) + (l === race.laps ? 0 : (W - L - R) / race.laps - 2), 2)}" height="6" class="band" fill="${F1.TYRES[d.tyre[i]]}"/>`; from = i + 1; } });
    const step = W < 520 ? 20 : 10, ticks = [1]; for (let l = step; l <= race.laps; l += step) ticks.push(l);
    host.innerHTML = `<svg role="img" aria-label="Pit score by lap for ${d.code}">${[0, 50, 100].map(v => `<line x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}" class="${v === 50 ? 'dash' : 'grid'}"/><text x="${L - 8}" y="${y(v) + 4}" text-anchor="end">${v}</text>`).join('')}
${bands}${ticks.map(l => `<text x="${x(l)}" y="${H - 6}" text-anchor="middle">${l}</text>`).join('')}
${d.pit.map((p, i) => `<line x1="${x(p)}" x2="${x(p)}" y1="${TP - 4}" y2="${H - B}" class="pit"/><text x="${x(p)}" y="${TP - 10}" text-anchor="${x(p) > W - 50 ? 'end' : 'middle'}" class="pitl">${i && x(p) - x(d.pit[i - 1]) < 48 ? (x(p) - x(d.pit[i - 1]) < 32 ? '' : p) : 'Pit ' + p}</text>`).join('')}
<path d="${path}" class="main"/><line class="now" y1="${TP - 4}" y2="${H - B}"/><circle class="dot" r="6"/></svg>`;
    const now = host.querySelector('.now'), dot = host.querySelector('.dot');
    host.classList.add('seek');
    const go = e => { const b = host.getBoundingClientRect(); seek(Math.max(1, Math.min(race.laps, Math.round((e.clientX - b.left - L) / (W - L - R) * (race.laps - 1) + 1)))); };
    host.onpointerdown = e => { host.setPointerCapture(e.pointerId); go(e); }; host.onpointermove = e => e.buttons && go(e);
    return lap => { const i = d.lap.indexOf(lap); now.setAttribute('x1', x(lap)); now.setAttribute('x2', x(lap));
      dot.style.display = i < 0 ? 'none' : ''; if (i >= 0) { dot.setAttribute('cx', x(lap)); dot.setAttribute('cy', y(d.score[i])); } };
  }

  function calibration(host) {
    const W = host.clientWidth, H = host.clientHeight, L = 44, R = 12, TP = 12, B = 46, x = v => L + v * (W - L - R), y = v => TP + (1 - v) * (H - TP - B), pc = v => v * 100 + '%';
    host.innerHTML = `<svg role="img" aria-label="Predicted score against how often a stop followed">${[0, .5, 1].map(v => `<line x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}" class="grid"/><text x="${L - 8}" y="${y(v) + 4}" text-anchor="end">${pc(v)}</text><text x="${x(v)}" y="${H - 24}" text-anchor="${v === 1 ? 'end' : 'middle'}">${pc(v)}</text>`).join('')}
<line x1="${x(0)}" y1="${y(0)}" x2="${x(1)}" y2="${y(1)}" class="dash"/><text x="${x(.62)}" y="${y(.7)}" text-anchor="end">If the score were a true chance</text>
<path class="main" d="M${DATA.curve.map(p => x(p[0]) + ' ' + y(p[1])).join('L')}"/>${DATA.curve.map(p => `<circle class="dot" r="5" cx="${x(p[0])}" cy="${y(p[1])}"/>`).join('')}
<text class="pitl" x="${x(.98)}" y="${y(.27)}" text-anchor="end">What happened</text><text x="${(L + W - R) / 2}" y="${H - 3}" text-anchor="middle">Model score</text></svg>`;
  }

  const raceBars = host => host.innerHTML = [...DATA.raceF1].sort((a, b) => b[1] - a[1]).map(([n, v]) => `<div class="hb"><span>${n}</span><i><b style="width:${v * 200}%"></b></i><em>${v.toFixed(2)}</em></div>`).join('');
  const seasonBars = (host, open) => { const max = Math.max(...DATA.season.map(r => r.stops)); host.innerHTML = DATA.season.map(r => { const has = DATA.races[r.race], tag = has ? 'a' : 'div'; return `<${tag} class="sb${has ? ' has' : ''}"${has ? ` href="#race" data-race="${r.race}" aria-label="Replay ${r.race}, ${r.stops} pit stops"` : ''}><em>${r.stops}</em><b style="height:${r.stops / max * 100}%"></b><span>${r.race}</span></${tag}>`; }).join('');
    host.onclick = e => { const a = e.target.closest('a'); if (a) open(a.dataset.race); }; };
  const key = host => host.innerHTML = ['S', 'M', 'H'].map(k => `<span style="--t:${F1.TYRES[k]}">${NAME[k]}</span>`).join('');

  // One replay: race, driver and lap, driven by #raceSel, #driver, #lap and #play.
  function replay(onLap, onPick) {
    const S = { name: 'Abu Dhabi', lap: 15, playing: !F1.calm, active: false }; let last = 0;
    const seek = l => { S.lap = l; paint(); };
    // After a driver's last lap, hold their final row. 90% of the distance counts as a finish, as in the F1 rules.
    const row = (d = S.d, l = S.lap) => { const end = d.lap[d.lap.length - 1], over = l > end; let i = d.lap.indexOf(over ? end : l); if (i < 0) return null;
      if (over) return { pos: d.pos[i], tyre: d.tyre[i], life: d.life[i], score: null, pit: false, over: end >= S.race.laps * .9 ? 'finished' : 'out', end };
      return { pos: d.pos[i], tyre: d.tyre[i], life: d.life[i], score: d.score[i], time: d.time[i], pit: d.pit.includes(l) }; };
    const button = () => { $('#play').innerHTML = S.playing ? '<svg viewBox="0 0 20 20" width="20" height="20" aria-hidden="true"><path fill="currentColor" d="M4 3h4v14H4zM12 3h4v14h-4z"/></svg><span>Pause</span>' : '<svg viewBox="0 0 20 20" width="20" height="20" aria-hidden="true"><path fill="currentColor" d="M5 2.5v15l12-7.5z"/></svg><span>Play</span>'; };
    function paint() { $('#lap').value = S.lap; $('#lap').style.setProperty('--p', (S.lap - 1) / (S.race.laps - 1) * 100 + '%'); $('#lapout').textContent = `Lap ${S.lap} of ${S.race.laps}`; onLap(S, row()); }
    function pick(code) { S.d = S.race.drivers.find(d => d.code === code) || S.race.drivers[0]; $('#driver').value = S.d.code; onPick(S); paint(); }
    function load(name) { S.name = name; S.race = DATA.races[name]; S.lap = Math.min(S.lap, S.race.laps); $('#lap').max = S.race.laps;
      $('#driver').innerHTML = [...S.race.drivers].sort((a, b) => a.code < b.code ? -1 : 1).map(d => `<option value="${d.code}">${d.code}, ${d.team}</option>`).join(''); pick(S.d ? S.d.code : 'VER'); }
    $('#raceSel').innerHTML = Object.keys(DATA.races).map(n => `<option>${n}</option>`).join(''); $('#raceSel').value = S.name;
    $('#raceSel').onchange = e => { S.lap = 1; load(e.target.value); }; $('#driver').onchange = e => pick(e.target.value);
    $('#lap').oninput = e => seek(+e.target.value);
    $('#play').onclick = () => { S.playing = !S.playing; if (S.playing && S.lap === S.race.laps) S.lap = 1; last = performance.now(); button(); };
    S.tick = t => { if (!S.active || !S.playing) { last = t; return; } if (t - last > (row()?.pit ? 1900 : 750)) { last = t; if (S.lap < S.race.laps) seek(S.lap + 1); else { S.playing = false; button(); } } };
    S.row = row; S.seek = seek; S.pick = pick; S.open = n => { S.lap = 1; $('#raceSel').value = n; load(n); S.playing = !F1.calm; button(); }; button(); load(S.name); return S;
  }
  const plural = n => n + (n === 1 ? ' lap' : ' laps');
  const say = (S, r) => !r ? `${S.d.code} has no record for lap ${S.lap}` : r.over === 'finished' ? `${S.d.code} finished ${plural(S.race.laps - r.end)} down, P${r.pos}` : r.over ? `${S.d.code} is out. Last lap: ${r.end}` : r.pit ? `${S.d.code} pits this lap` : `${S.d.code} is on ${NAME[r.tyre].toLowerCase()} tyres, ${plural(r.life)} old`;

  // Turns the scenery on or off. It starts off when the system asks for reduced motion.
  function motion(then = () => {}) { const b = $('#motion'), f = () => { b.textContent = F1.calm ? 'Motion off' : 'Motion on'; b.setAttribute('aria-pressed', !F1.calm); document.body.classList.toggle('calm', F1.calm); then(); }; b.onclick = () => { F1.calm = !F1.calm; f(); }; f(); }

  // Tabs routed on the hash: season, race, model.
  function views(show, before = f => f(), home = 'season') {
    const ids = ['season', 'race', 'model'], want = () => ids.includes(location.hash.slice(1)) ? location.hash.slice(1) : home; let first = true;
    const go = () => { const id = want(), f = () => { ids.forEach(i => { $('#v-' + i).hidden = i !== id; const a = $(`nav a[href="#${i}"]`); i === id ? a.setAttribute('aria-current', 'page') : a.removeAttribute('aria-current'); }); scrollTo(0, 0); show(id); }; first ? f() : before(f); first = false; };
    addEventListener('hashchange', go); go();
  }
  return { $, NAME, key, motion, plural, scoreChart, calibration, raceBars, seasonBars, replay, say, views };
})();
