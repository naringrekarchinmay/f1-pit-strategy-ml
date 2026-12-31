/* One generic open-wheel car, built from code, shared by every demo. Needs three.js r128.
   Metres. Nose points to +x, y is up. No team marks or sponsor logos. */
window.F1 = (() => {
  const T = THREE, V = (x, y, z) => new T.Vector3(x, y, z);
  const TYRES = { S: '#ff2b47', M: '#ffc906', H: '#f4f6fa', I: '#35c46a', U: '#9aa6b8' };
  const TEAMS = { 'Red Bull Racing': '#2b4fc4', McLaren: '#ff8000', Ferrari: '#e8002d', Mercedes: '#27e0cb', 'Aston Martin': '#1f8f70', Alpine: '#ff87bc', Williams: '#3f9bff', 'Racing Bulls': '#8aa4ff', 'Kick Sauber': '#52e252', 'Haas F1 Team': '#c5c9cf' };

  // Skin a list of superellipse cross-sections [x, y, z, height, width, squareness].
  function loft(keys, mat, seg = 40, rings = 72) {
    const pos = [], uv = [], idx = [], n = keys.length - 1;
    const at = t => {
      const i = Math.min(Math.floor(t * n), n - 1), f = t * n - i;
      const p = [keys[Math.max(i - 1, 0)], keys[i], keys[i + 1], keys[Math.min(i + 2, n)]];
      return p[1].map((_, k) => { const [a, b, c, d] = p.map(q => q[k]);
        return .5 * (2 * b + (c - a) * f + (2 * a - 5 * b + 4 * c - d) * f * f + (3 * b - a - 3 * c + d) * f * f * f); });
    };
    for (let r = 0; r <= rings; r++) {
      const [x, y, z, h, w, e] = at(r / rings);
      for (let s = 0; s <= seg; s++) {
        const a = s / seg * Math.PI * 2 - Math.PI / 2, c = Math.cos(a), q = Math.sin(a), k = 2 / e;
        pos.push(x, y + Math.sign(q) * Math.abs(q) ** k * h / 2, z + Math.sign(c) * Math.abs(c) ** k * w / 2);
        uv.push(r / rings, s / seg);
      }
    }
    const row = seg + 1;
    for (let r = 0; r < rings; r++) for (let s = 0; s < seg; s++) { const a = r * row + s, b = a + row; idx.push(a, a + 1, b, b, a + 1, b + 1); }
    for (const r of [0, rings]) { const c = pos.length / 3, [x, y, z] = at(r / rings); pos.push(x, y, z); uv.push(r / rings, .5);
      for (let s = 0; s < seg; s++) idx.push(...(r ? [c, r * row + s, r * row + s + 1] : [c, s + 1, s])); }
    const g = new T.BufferGeometry();
    g.setAttribute('position', new T.Float32BufferAttribute(pos, 3)); g.setAttribute('uv', new T.Float32BufferAttribute(uv, 2));
    g.setIndex(idx); g.computeVertexNormals();
    return new T.Mesh(g, mat);
  }
  function paint(draw) {
    const c = document.createElement('canvas'); c.width = 2048; c.height = 1024; draw(c.getContext('2d'), 2048, 1024);
    const t = new T.CanvasTexture(c); t.encoding = T.sRGBEncoding; t.anisotropy = 8; return t;
  }
  function plate(pts, depth, mat) {
    const s = new T.Shape(pts.map(p => new T.Vector2(p[0], p[1])));
    const g = new T.ExtrudeGeometry(s, { depth, bevelEnabled: true, bevelSize: .008, bevelThickness: .006, bevelSegments: 2 });
    g.translate(0, 0, -depth / 2); return new T.Mesh(g, mat);
  }
  const rod = (a, b, r, mat) => { const d = b.clone().sub(a), m = new T.Mesh(new T.CylinderGeometry(r, r, d.length(), 8), mat);
    m.position.copy(a).add(b).multiplyScalar(.5); m.quaternion.setFromUnitVectors(V(0, 1, 0), d.normalize()); m.scale.z = .5; return m; };
  // A wing element: an aerofoil swept across the car, rising toward its tips by `lift`.
  function foil(x, y, chord, span, tilt, lift, sweep, mat) {
    const keys = [], N = 14, g = new T.BufferGeometry(), pos = [], idx = [];
    const prof = [[.5, 0], [.36, .045], [.1, .06], [-.25, .035], [-.5, 0], [-.25, -.005], [.1, -.02], [.36, -.03]];
    for (let i = 0; i <= N; i++) { const s = i / N * 2 - 1, t = Math.abs(s);
      for (const [u, v] of prof) { const c = Math.cos(tilt), q = Math.sin(tilt), a = u * chord, b = v * chord;
        pos.push(x - sweep * t * t + a * c + b * q, y + lift * t ** 3 - a * q + b * c, s * span / 2); } }
    const m = prof.length;
    for (let i = 0; i < N; i++) for (let j = 0; j < m; j++) { const a = i * m + j, b = i * m + (j + 1) % m; idx.push(a, b, a + m, b, b + m, a + m); }
    g.setAttribute('position', new T.Float32BufferAttribute(pos, 3)); g.setIndex(idx); g.computeVertexNormals();
    return new T.Mesh(g, mat);
  }

  function car({ base = '#0d1f4f', red = '#e4123f', yellow = '#ffc906', tyre = 'M', flat = false } = {}) {
    const lin = c => new T.Color(c).convertSRGBToLinear();
    const mk = (hex, rough = .32, metal = .1, extra = {}, color = lin(hex)) => flat
      ? new T.MeshToonMaterial({ color, side: T.DoubleSide, ...(extra.map ? { map: extra.map } : {}) })
      : new T.MeshPhysicalMaterial({ color, roughness: rough, metalness: metal, side: T.DoubleSide, ...extra });
    const gloss = { clearcoat: 1, clearcoatRoughness: .08 };
    const mBase = mk(base, .36, .25, gloss), mRed = mk(red, .32, .1, gloss), mYel = mk(yellow, .35, .05, gloss);
    const carbon = mk('#14171d', .55, .3), rubber = mk('#101114', .92, 0), metal = mk('#39404d', .35, .8), band = mk(TYRES[tyre], .6, 0);
    band.emissive.copy(band.color).multiplyScalar(.35);
    const g = new T.Group(), add = (...m) => { m.forEach(o => { o.castShadow = o.receiveShadow = true; g.add(o); }); };

    const noseTex = paint((c, w, h) => { c.fillStyle = base; c.fillRect(0, 0, w, h);
      c.fillStyle = yellow; c.fillRect(0, 0, w * .2, h);
      c.fillStyle = red; c.fillRect(w * .2, 0, w * .035, h);
      c.beginPath(); c.moveTo(w * .235, h * .5); c.lineTo(w, h * .40); c.lineTo(w, h * .60); c.fill(); });
    const coverTex = paint((c, w, h) => { c.fillStyle = base; c.fillRect(0, 0, w, h);
      c.fillStyle = red; for (const f of [0, 1]) { c.save(); if (f) { c.translate(0, h); c.scale(1, -1); }
        c.beginPath(); c.moveTo(w * .12, h * .5); c.lineTo(w * .3, h * .5); c.lineTo(w * .78, h * .2); c.lineTo(w * .56, h * .2); c.fill();
        c.fillStyle = yellow; c.beginPath(); c.moveTo(w * .33, h * .5); c.lineTo(w * .37, h * .5); c.lineTo(w * .85, h * .2); c.lineTo(w * .81, h * .2); c.fill(); c.fillStyle = red; c.restore(); } });
    const podTex = paint((c, w, h) => { c.fillStyle = base; c.fillRect(0, 0, w, h);
      c.fillStyle = red; c.beginPath(); c.moveTo(w * .1, 0); c.lineTo(w * .32, 0); c.lineTo(w * .62, h); c.lineTo(w * .4, h); c.fill();
      c.fillStyle = yellow; c.beginPath(); c.moveTo(w * .35, 0); c.lineTo(w * .39, 0); c.lineTo(w * .69, h); c.lineTo(w * .65, h); c.fill(); });
    const skin = map => mk('#ffffff', .34, .15, { map, ...gloss });

    add(loft([[2.72, .2, 0, .05, .16, 2.4], [2.6, .22, 0, .11, .24, 2.6], [2.2, .28, 0, .18, .3, 2.8], [1.7, .37, 0, .28, .36, 3], [1.15, .45, 0, .4, .48, 3.2], [.7, .47, 0, .47, .62, 3.4], [.2, .46, 0, .46, .72, 3.4], [-.4, .42, 0, .42, .66, 3], [-1.2, .36, 0, .34, .4, 2.6], [-2.1, .33, 0, .2, .2, 2.4]], skin(noseTex)));
    add(loft([[-.14, .84, 0, .24, .26, 2.3], [-.26, .78, 0, .42, .34, 2.3], [-.5, .7, 0, .56, .46, 2.2], [-.95, .62, 0, .58, .44, 2.1], [-1.45, .53, 0, .46, .3, 2], [-1.95, .44, 0, .28, .16, 2], [-2.3, .4, 0, .14, .1, 2]], skin(coverTex)));
    const inlet = loft([[-.125, .85, 0, .16, .18, 2.3], [-.2, .85, 0, .16, .18, 2.3]], carbon, 24, 4); add(inlet);
    add(plate([[-.6, .92], [-1.0, .9], [-2.12, .62], [-2.12, .5], [-1.2, .6]], .012, mBase));
    for (const s of [1, -1]) {
      add(loft([[.5, .44, s * .54, .3, .42, 3.4], [.36, .43, s * .56, .37, .5, 3.4], [0, .4, s * .56, .4, .54, 3], [-.5, .34, s * .5, .34, .52, 2.8], [-1.0, .27, s * .4, .24, .42, 2.6], [-1.5, .21, s * .3, .12, .24, 2.4]], skin(podTex)));
      add(loft([[.512, .47, s * .56, .17, .32, 4], [.44, .47, s * .56, .17, .32, 4]], carbon, 24, 4));
      add(plate([[1.0, .07], [.95, .2], [.5, .24], [.3, .1]], .012, carbon).translateZ(s * .66));
      add(rod(V(.52, .66, s * .33), V(.46, .74, s * .52), .012, carbon));
      const mirror = new T.Mesh(new T.BoxGeometry(.06, .07, .17), mRed); mirror.position.set(.46, .76, s * .57); add(mirror);
    }
    // Floor
    const plan = [[1.05, .28], [.75, .62], [.4, .8], [-1.05, .8], [-1.3, .52], [-2.15, .46]], sh = new T.Shape();
    plan.forEach(([x, z], i) => i ? sh.lineTo(x, z) : sh.moveTo(x, z)); [...plan].reverse().forEach(([x, z]) => sh.lineTo(x, -z));
    const floor = new T.Mesh(new T.ExtrudeGeometry(sh, { depth: .035, bevelEnabled: false }), carbon); floor.rotation.x = Math.PI / 2; floor.position.y = .1; add(floor);
    // Cockpit, helmet, halo
    const pit = new T.Mesh(new T.SphereGeometry(1, 32, 16), carbon); pit.scale.set(.4, .07, .25); pit.position.set(.3, .69, 0); add(pit);
    const helmet = new T.Mesh(new T.SphereGeometry(.135, 32, 24), mYel); helmet.scale.set(1.1, 1, .92); helmet.position.set(.14, .8, 0); add(helmet);
    const visor = new T.Mesh(new T.SphereGeometry(.139, 32, 12, Math.PI * .62, Math.PI * .76, Math.PI * .36, Math.PI * .2), carbon); visor.scale.set(1.1, 1, .92); visor.position.copy(helmet.position); visor.rotation.y = 0; add(visor);
    const hal = new T.CatmullRomCurve3([V(-.22, .8, -.27), V(0, .91, -.31), V(.35, .95, -.27), V(.6, .94, -.13), V(.68, .93, 0), V(.6, .94, .13), V(.35, .95, .27), V(0, .91, .31), V(-.22, .8, .27)]);
    add(new T.Mesh(new T.TubeGeometry(hal, 64, .026, 10), carbon), rod(V(.67, .93, 0), V(.86, .64, 0), .024, carbon));
    // Front wing
    add(foil(2.62, .11, .34, 1.86, .04, .03, .16, mBase), foil(2.45, .165, .2, 1.84, .28, .035, .16, mRed), foil(2.32, .225, .16, 1.82, .45, .04, .16, mYel));
    for (const s of [1, -1]) add(plate([[2.68, .06], [2.6, .24], [2.05, .32], [1.98, .08]], .014, mBase).translateZ(s * .93), rod(V(2.55, .13, s * .08), V(2.5, .22, s * .08), .02, mYel));
    // Rear wing
    add(foil(-2.42, .84, .36, .98, .16, 0, 0, mBase), foil(-2.62, .93, .2, .98, .6, 0, 0, mRed), foil(-2.4, .42, .2, .9, .3, 0, 0, carbon));
    for (const s of [1, -1]) add(plate([[-2.18, .92], [-2.22, .6], [-2.35, .28], [-2.62, .28], [-2.72, .62], [-2.74, 1.02], [-2.3, 1.0]], .014, mBase).translateZ(s * .5));
    add(rod(V(-2.1, .42, 0), V(-2.4, .83, 0), .022, carbon));
    const lamp = new T.Mesh(new T.BoxGeometry(.03, .13, .07), new T.MeshBasicMaterial({ color: '#ff2038' })); lamp.position.set(-2.4, .3, 0); add(lamp);
    const cam = new T.Mesh(new T.BoxGeometry(.13, .035, .2), mYel); cam.position.set(-.3, 1.02, 0); add(cam);
    // Wheels and suspension
    const wheels = [];
    for (const [x, w, z] of [[1.72, .33, .8], [-1.72, .42, .77]]) for (const s of [1, -1]) {
      const wheel = new T.Group(), R = .36, hw = w / 2;
      const prof = [[.23, -hw], [.3, -hw - .008], [.335, -hw + .012], [R, -hw + .055], [R, hw - .055], [.335, hw - .012], [.3, hw + .008], [.23, hw]].map(p => new T.Vector2(...p));
      const tyreM = new T.Mesh(new T.LatheGeometry(prof, 56), rubber); tyreM.rotation.x = Math.PI / 2; wheel.add(tyreM);
      for (const o of [1, -1]) { const ring = new T.Mesh(new T.RingGeometry(.262, .296, 56, 1, .25, Math.PI - .5), band); ring.position.z = o * (hw + .0125); wheel.add(ring);
        const r2 = ring.clone(); r2.rotation.z = Math.PI; wheel.add(r2);
        const rim = new T.Mesh(new T.CylinderGeometry(.232, .232, .015, 48), carbon); rim.rotation.x = Math.PI / 2; rim.position.z = o * (hw - .03); wheel.add(rim);
        for (let k = 0; k < 10; k++) { const sp = new T.Mesh(new T.BoxGeometry(.19, .018, .014), metal); const a = k * Math.PI / 5; sp.position.set(Math.cos(a) * .125, Math.sin(a) * .125, o * (hw - .018)); sp.rotation.z = a; wheel.add(sp); }
        const nut = new T.Mesh(new T.CylinderGeometry(.036, .036, .04, 16), mRed); nut.rotation.x = Math.PI / 2; nut.position.z = o * (hw - .01); wheel.add(nut); }
      wheel.position.set(x, R, s * z); wheel.traverse(o => o.castShadow = true); g.add(wheel); wheels.push(wheel);
      const inX = x > 0 ? [1.45, 1.95] : [-1.35, -1.95], bz = x > 0 ? .15 : .1, hubZ = s * (z - hw);
      for (const [dy, by] of [[.12, .46], [-.12, .27]]) for (const ix of inX) add(rod(V(ix, by, s * bz), V(x, R + dy, hubZ), .014, carbon));
    }
    return { group: g, wheels,
      setTyre(k) { band.color.copy(lin(TYRES[k] || TYRES.U)); band.emissive.copy(band.color).multiplyScalar(.35); },
      spin(d) { for (const w of wheels) w.rotation.z -= d / .36; } };
  }

  // House colours for the default team, a plain two-tone car for the rest.
  const livery = t => !t || t === 'Red Bull Racing' ? {} : { base: TEAMS[t], red: '#10182e', yellow: '#ffffff' };
  const drop = g => g.traverse(o => { if (o.isMesh) { o.geometry.dispose(); o.material.map?.dispose(); o.material.dispose(); } });

  // Studio reflections: a dark box with a few light strips.
  function studio(renderer, tint = '#27468f') {
    const s = new T.Scene(); s.background = new T.Color('#060b1a');
    const strip = (w, h, x, y, z, c, k) => { const m = new T.Mesh(new T.PlaneGeometry(w, h), new T.MeshBasicMaterial({ color: new T.Color(c).multiplyScalar(k), side: T.DoubleSide })); m.position.set(x, y, z); m.lookAt(0, 0, 0); s.add(m); };
    strip(14, 1.6, 0, 7, 3, '#ffffff', 7); strip(14, .8, 0, 6, -5, '#dfe9ff', 6); strip(9, 2, -8, 2, 6, tint, 4); strip(9, 2, 8, 2, -6, '#ff3d5e', 3); strip(6, 1, 9, 3, 5, '#fff3d0', 4);
    const p = new T.PMREMGenerator(renderer), t = p.fromScene(s, .02).texture; p.dispose(); return t;
  }
  function renderer(canvas, alpha = true) {
    const r = new T.WebGLRenderer({ canvas, alpha, antialias: true, preserveDrawingBuffer: false });
    r.outputEncoding = T.sRGBEncoding; r.toneMapping = T.ACESFilmicToneMapping; r.setPixelRatio(Math.min(devicePixelRatio, 2)); return r;
  }
  // Render the car once from above or the side, one image per colour. Used where many cars are on screen.
  function sprites(list, view = 'top', width = 440) {
    const c = document.createElement('canvas'), r = new T.WebGLRenderer({ canvas: c, alpha: true, antialias: true, preserveDrawingBuffer: true });
    const top = view === 'top', hh = top ? 1.1 : .62, w = 2.9; r.outputEncoding = T.sRGBEncoding; r.setSize(width, Math.round(width * hh / w), false);
    const s = new T.Scene(), o = new T.OrthographicCamera(-w, w, hh, -hh, .1, 20); s.environment = studio(r);
    s.add(new T.HemisphereLight('#fff', '#8090b0', .35)); const d = new T.DirectionalLight('#fff', 1.1); d.position.set(3, 6, 3); s.add(d);
    if (top) { o.position.set(0, 9, 0); o.up.set(0, 0, -1); o.lookAt(0, 0, 0); } else { o.position.set(0, .55, 9); o.lookAt(0, .55, 0); }
    const out = list.map(opt => { const k = car(opt); s.add(k.group); r.render(s, o); s.remove(k.group); return c.toDataURL('image/png'); });
    r.dispose(); r.forceContextLoss(); return out;
  }
  return { car, livery, drop, studio, renderer, sprites, TYRES, TEAMS, calm: matchMedia('(prefers-reduced-motion: reduce)').matches };
})();
