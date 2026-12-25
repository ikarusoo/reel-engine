/**
 * ReelEngine — Pillar 6: Deterministic 3D WebGL / Three.js Engine
 * (engine/engine_3d.js)
 *
 * 100% deterministic pure function of timeline time `t` (zero requestAnimationFrame,
 * zero Date.now, seeded PRNG starfields) so headless Chrome CDP + optical 180-deg
 * multi-sample shutter-angle motion blur renders bit-exact 1080p & 4K 3D frames.
 */

import * as THREE from "/vendor/three.module.js";
import { mulberry32, clamp, lerp } from "/renderer/motion_choreography.js";

export { THREE };

export class Reel3DEngine {
  constructor(canvas, { width = 1080, height = 1920, dpr = 1 } = {}) {
    this.canvas = canvas;
    this.width = width;
    this.height = height;

    this.renderer = new THREE.WebGLRenderer({
      canvas,
      antialias: true,
      alpha: false,
      preserveDrawingBuffer: true,
      powerPreference: "high-performance",
    });
    this.renderer.setPixelRatio(dpr);
    this.renderer.setSize(width, height, false);
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.25;
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x05070d);
    this.scene.fog = new THREE.FogExp2(0x05070d, 0.022);

    this.camera = new THREE.PerspectiveCamera(44, width / height, 0.1, 220);
    this.camera.position.set(0, 0.4, 9.5);

    this._initLights();
  }

  _initLights() {
    const hemi = new THREE.HemisphereLight(0x7dd3fc, 0x1e1b4b, 0.75);
    this.scene.add(hemi);

    this.keyLight = new THREE.DirectionalLight(0xfff4d6, 2.2);
    this.keyLight.position.set(6, 9, 8);
    this.scene.add(this.keyLight);

    this.cyanRim = new THREE.PointLight(0x38bdf8, 45, 32, 1.5);
    this.cyanRim.position.set(-6.5, 2.5, 4.0);
    this.scene.add(this.cyanRim);

    this.crimsonRim = new THREE.PointLight(0xef4444, 42, 32, 1.5);
    this.crimsonRim.position.set(6.5, -1.8, 3.5);
    this.scene.add(this.crimsonRim);

    this.goldAccent = new THREE.PointLight(0xfacc15, 24, 24, 1.6);
    this.goldAccent.position.set(0, 5.5, -3.5);
    this.scene.add(this.goldAccent);
  }

  setCamera({ pos = [0, 0, 9.5], target = [0, 0, 0], fov = 44, roll = 0 } = {}) {
    if (this.camera.fov !== fov) {
      this.camera.fov = fov;
      this.camera.updateProjectionMatrix();
    }
    this.camera.position.set(pos[0], pos[1], pos[2]);
    this.camera.lookAt(target[0], target[1], target[2]);
    if (roll !== 0) {
      this.camera.rotateZ(roll);
    }
  }

  render() {
    this.renderer.render(this.scene, this.camera);
  }
}

/**
 * Deterministic 3D Starfield + Hyperspace Light-Speed Streak Tunnel
 */
export function createStarfield3D(count = 2400, seed = 1977) {
  const rand = mulberry32(seed);
  const group = new THREE.Group();

  // Base crisp star points
  const positions = new Float32Array(count * 3);
  const colors = new Float32Array(count * 3);
  const baseZ = new Float32Array(count);

  const palette = [
    new THREE.Color(0xffffff),
    new THREE.Color(0xbae6fd),
    new THREE.Color(0xfef08a),
    new THREE.Color(0xfecaca),
  ];

  for (let i = 0; i < count; i++) {
    const r = 4.5 + rand() * 38.0;
    const theta = rand() * Math.PI * 2;
    positions[i * 3] = Math.cos(theta) * r;
    positions[i * 3 + 1] = Math.sin(theta) * r;
    const z = -90 + rand() * 105;
    positions[i * 3 + 2] = z;
    baseZ[i] = z;

    const c = palette[Math.floor(rand() * palette.length)];
    const bright = 0.55 + rand() * 0.45;
    colors[i * 3] = c.r * bright;
    colors[i * 3 + 1] = c.g * bright;
    colors[i * 3 + 2] = c.b * bright;
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));

  const mat = new THREE.PointsMaterial({
    size: 0.16,
    vertexColors: true,
    transparent: true,
    opacity: 0.92,
    depthWrite: false,
  });
  const points = new THREE.Points(geo, mat);
  group.add(points);

  // Hyperspace streak lines (visible when warp > 0.05)
  const streakCount = 320;
  const sPos = new Float32Array(streakCount * 6);
  const sBase = [];
  for (let i = 0; i < streakCount; i++) {
    const r = 2.6 + rand() * 14.0;
    const th = rand() * Math.PI * 2;
    const x = Math.cos(th) * r;
    const y = Math.sin(th) * r;
    const z = -70 + rand() * 82;
    sBase.push({ x, y, z });
  }
  const sGeo = new THREE.BufferGeometry();
  sGeo.setAttribute("position", new THREE.BufferAttribute(sPos, 3));
  const sMat = new THREE.LineBasicMaterial({
    color: 0xbae6fd,
    transparent: true,
    opacity: 0.0,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });
  const streaks = new THREE.LineSegments(sGeo, sMat);
  group.add(streaks);

  group.userData.update = (t, warp = 0.0) => {
    const posAttr = geo.getAttribute("position");
    const speed = 2.2 + warp * 36.0;
    for (let i = 0; i < count; i++) {
      let z = ((baseZ[i] + t * speed + 90) % 105) - 90;
      posAttr.setZ(i, z);
    }
    posAttr.needsUpdate = true;

    sMat.opacity = clamp(warp * 0.95, 0, 0.92);
    if (warp > 0.02) {
      const sp = sGeo.getAttribute("position");
      const len = 0.8 + warp * 16.0;
      for (let i = 0; i < streakCount; i++) {
        const b = sBase[i];
        const z = ((b.z + t * (12 + warp * 58) + 70) % 82) - 70;
        sp.setXYZ(i * 2, b.x, b.y, z);
        sp.setXYZ(i * 2 + 1, b.x, b.y, z - len);
      }
      sp.needsUpdate = true;
    }
  };

  return group;
}

/**
 * Scene 1 Hero: Detailed 3D Dual-Blade Lightsaber Hilt + Glowing Kyber Core + Compass Rings
 */
export function buildLightsaber3D() {
  const g = new THREE.Group();

  const chromeMat = new THREE.MeshStandardMaterial({ color: 0xdbeafe, metalness: 0.92, roughness: 0.18 });
  const darkMetal = new THREE.MeshStandardMaterial({ color: 0x1e293b, metalness: 0.85, roughness: 0.34 });
  const goldMat = new THREE.MeshStandardMaterial({ color: 0xfacc15, metalness: 0.88, roughness: 0.22, emissive: 0x713f12, emissiveIntensity: 0.25 });

  // Central hilt cylinder
  const hilt = new THREE.Mesh(new THREE.CylinderGeometry(0.24, 0.26, 1.55, 32), darkMetal);
  g.add(hilt);

  // Ribbed chrome grip rings
  for (let i = -3; i <= 3; i++) {
    if (i === 0) continue;
    const ring = new THREE.Mesh(new THREE.TorusGeometry(0.265, 0.032, 16, 36), chromeMat);
    ring.rotation.x = Math.PI / 2;
    ring.position.y = i * 0.19;
    g.add(ring);
  }

  // Emitter shrouds top & bottom
  const topEmit = new THREE.Mesh(new THREE.CylinderGeometry(0.32, 0.24, 0.24, 32), chromeMat);
  topEmit.position.y = 0.84;
  g.add(topEmit);
  const botEmit = new THREE.Mesh(new THREE.CylinderGeometry(0.24, 0.32, 0.24, 32), chromeMat);
  botEmit.position.y = -0.84;
  g.add(botEmit);

  // Gold crossguard bar
  const guard = new THREE.Mesh(new THREE.BoxGeometry(1.45, 0.12, 0.16), goldMat);
  g.add(guard);

  // Glowing central Kyber crystal
  const kyberMat = new THREE.MeshPhysicalMaterial({
    color: 0xfef08a,
    emissive: 0xfacc15,
    emissiveIntensity: 1.6,
    roughness: 0.08,
    metalness: 0.1,
    transmission: 0.5,
  });
  const kyber = new THREE.Mesh(new THREE.OctahedronGeometry(0.30, 0), kyberMat);
  g.add(kyber);

  // Dual plasma blades (Upper Jedi Cyan + Lower Sith Crimson)
  const cyanCore = new THREE.Mesh(
    new THREE.CylinderGeometry(0.065, 0.065, 2.55, 24),
    new THREE.MeshBasicMaterial({ color: 0xe0f2fe })
  );
  cyanCore.position.y = 2.22;
  g.add(cyanCore);
  const cyanAura = new THREE.Mesh(
    new THREE.CylinderGeometry(0.135, 0.135, 2.6, 24),
    new THREE.MeshBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.45, blending: THREE.AdditiveBlending })
  );
  cyanAura.position.y = 2.22;
  g.add(cyanAura);

  const redCore = new THREE.Mesh(
    new THREE.CylinderGeometry(0.065, 0.065, 2.55, 24),
    new THREE.MeshBasicMaterial({ color: 0xfee2e2 })
  );
  redCore.position.y = -2.22;
  g.add(redCore);
  const redAura = new THREE.Mesh(
    new THREE.CylinderGeometry(0.135, 0.135, 2.6, 24),
    new THREE.MeshBasicMaterial({ color: 0xef4444, transparent: true, opacity: 0.45, blending: THREE.AdditiveBlending })
  );
  redAura.position.y = -2.22;
  g.add(redAura);

  // Outer rotating galactic astrolabe rings
  const ring1 = new THREE.Mesh(new THREE.TorusGeometry(2.55, 0.035, 16, 96), goldMat);
  const ring2 = new THREE.Mesh(new THREE.TorusGeometry(2.15, 0.022, 16, 96), chromeMat);
  ring2.rotation.x = Math.PI / 3;
  g.add(ring1, ring2);

  g.userData.update = (t) => {
    kyber.rotation.y = t * 1.8;
    kyber.rotation.x = t * 0.9;
    ring1.rotation.z = t * 0.35;
    ring1.rotation.y = Math.sin(t * 0.6) * 0.45;
    ring2.rotation.y = -t * 0.55;
    ring2.rotation.x = Math.PI / 3 + Math.cos(t * 0.5) * 0.25;
  };
  return g;
}

/**
 * Scene 2 Hero: 3D Force Balance Gyroscope (Orbiting Jedi Cyan & Sith Crimson Spheres)
 */
export function buildForceGyro3D() {
  const g = new THREE.Group();
  const ringMat = new THREE.MeshStandardMaterial({ color: 0x94a3b8, metalness: 0.9, roughness: 0.22 });
  const goldRingMat = new THREE.MeshStandardMaterial({ color: 0xfacc15, metalness: 0.88, roughness: 0.2 });

  const r1 = new THREE.Mesh(new THREE.TorusGeometry(2.1, 0.04, 16, 90), goldRingMat);
  const r2 = new THREE.Mesh(new THREE.TorusGeometry(1.65, 0.032, 16, 90), ringMat);
  const r3 = new THREE.Mesh(new THREE.TorusGeometry(1.2, 0.028, 16, 90), ringMat);
  g.add(r1, r2, r3);

  const core = new THREE.Mesh(
    new THREE.IcosahedronGeometry(0.42, 1),
    new THREE.MeshStandardMaterial({ color: 0xfef08a, emissive: 0xfacc15, emissiveIntensity: 1.2, metalness: 0.3, roughness: 0.15 })
  );
  g.add(core);

  const jediOrb = new THREE.Mesh(
    new THREE.SphereGeometry(0.36, 32, 32),
    new THREE.MeshStandardMaterial({ color: 0xbae6fd, emissive: 0x38bdf8, emissiveIntensity: 1.6, roughness: 0.1 })
  );
  const sithOrb = new THREE.Mesh(
    new THREE.SphereGeometry(0.36, 32, 32),
    new THREE.MeshStandardMaterial({ color: 0xfecaca, emissive: 0xef4444, emissiveIntensity: 1.6, roughness: 0.1 })
  );
  g.add(jediOrb, sithOrb);

  g.userData.update = (t) => {
    r1.rotation.set(t * 0.55, t * 0.4, 0);
    r2.rotation.set(-t * 0.7, t * 0.35, Math.PI / 4);
    r3.rotation.set(t * 0.45, -t * 0.85, 0);
    core.rotation.y = t * 1.1;
    const ang = t * 1.35;
    jediOrb.position.set(Math.cos(ang) * 1.9, Math.sin(ang * 0.7) * 0.55, Math.sin(ang) * 1.9);
    sithOrb.position.set(Math.cos(ang + Math.PI) * 1.9, -Math.sin(ang * 0.7) * 0.55, Math.sin(ang + Math.PI) * 1.9);
  };
  return g;
}

/**
 * Scene 3 Hero: 3D Galactic Senate Holographic Rotunda (shifts Republic -> Order 66 Crimson)
 */
export function buildSenateRotunda3D() {
  const g = new THREE.Group();
  const ringMats = [];
  const podMat = new THREE.MeshStandardMaterial({ color: 0x38bdf8, emissive: 0x0284c7, emissiveIntensity: 0.9, metalness: 0.6, roughness: 0.25 });

  for (let tier = 0; tier < 4; tier++) {
    const rad = 1.15 + tier * 0.52;
    const mat = new THREE.MeshStandardMaterial({
      color: 0xfacc15,
      emissive: 0xca8a04,
      emissiveIntensity: 0.65,
      metalness: 0.8,
      roughness: 0.25,
    });
    ringMats.push(mat);
    const torus = new THREE.Mesh(new THREE.TorusGeometry(rad, 0.035, 14, 72), mat);
    torus.rotation.x = Math.PI / 2;
    torus.position.y = -0.9 + tier * 0.58;
    g.add(torus);

    // Floating Senate pods along each tier
    const pods = 6 + tier * 2;
    for (let p = 0; p < pods; p++) {
      const a = (p / pods) * Math.PI * 2 + tier * 0.4;
      const pod = new THREE.Mesh(new THREE.CylinderGeometry(0.11, 0.07, 0.14, 12), podMat);
      pod.position.set(Math.cos(a) * rad, torus.position.y + 0.12, Math.sin(a) * rad);
      g.add(pod);
    }
  }

  // Central Chancellor Spire
  const spire = new THREE.Mesh(
    new THREE.CylinderGeometry(0.14, 0.26, 2.2, 24),
    new THREE.MeshStandardMaterial({ color: 0x1e293b, metalness: 0.9, roughness: 0.22 })
  );
  spire.position.y = -0.1;
  g.add(spire);

  const holoBeam = new THREE.Mesh(
    new THREE.ConeGeometry(1.1, 2.2, 32, 1, true),
    new THREE.MeshBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.14, side: THREE.DoubleSide, blending: THREE.AdditiveBlending })
  );
  holoBeam.position.y = 0.6;
  holoBeam.rotation.x = Math.PI;
  g.add(holoBeam);

  g.userData.update = (t, corrupt = 0) => {
    g.rotation.y = t * 0.42;
    const cGold = new THREE.Color(0xfacc15).lerp(new THREE.Color(0xef4444), corrupt);
    const cCyan = new THREE.Color(0x38bdf8).lerp(new THREE.Color(0xdc2626), corrupt);
    ringMats.forEach((m) => {
      m.color.copy(cGold);
      m.emissive.copy(cGold).multiplyScalar(0.55);
    });
    podMat.color.copy(cCyan);
    podMat.emissive.copy(cCyan).multiplyScalar(0.6);
    holoBeam.material.color.copy(cCyan);
  };
  return g;
}

/**
 * Scene 4 Hero: 3D Anakin -> Darth Vader Obsidian Mask Armor + Corrupting Kyber Prism
 */
export function buildKyberVaderPrism3D() {
  const g = new THREE.Group();
  const obsidian = new THREE.MeshStandardMaterial({ color: 0x0f172a, metalness: 0.92, roughness: 0.18 });
  const kyberMat = new THREE.MeshStandardMaterial({
    color: 0x38bdf8,
    emissive: 0x38bdf8,
    emissiveIntensity: 1.8,
    metalness: 0.25,
    roughness: 0.08,
  });

  // Faceted tall Kyber crystal core
  const crystal = new THREE.Mesh(new THREE.OctahedronGeometry(1.15, 0), kyberMat);
  crystal.scale.set(0.75, 1.55, 0.75);
  g.add(crystal);

  // Orbiting obsidian angular armor shards (Darth Vader helmet silhouette motif)
  const shards = [];
  for (let i = 0; i < 6; i++) {
    const a = (i / 6) * Math.PI * 2;
    const shard = new THREE.Mesh(new THREE.ConeGeometry(0.42, 1.45, 4), obsidian);
    shard.position.set(Math.cos(a) * 1.75, Math.sin(a * 2) * 0.35, Math.sin(a) * 1.75);
    shard.lookAt(0, 0, 0);
    g.add(shard);
    shards.push({ mesh: shard, angle: a });
  }

  const cage = new THREE.Mesh(new THREE.TorusGeometry(2.05, 0.045, 12, 6), obsidian);
  g.add(cage);

  g.userData.update = (t, corrupt = 0) => {
    const col = new THREE.Color(0x38bdf8).lerp(new THREE.Color(0xef4444), clamp(corrupt));
    kyberMat.color.copy(col);
    kyberMat.emissive.copy(col);
    crystal.rotation.y = t * 1.1;
    crystal.rotation.z = Math.sin(t * 0.9) * 0.16;
    cage.rotation.set(t * 0.4, t * 0.65, 0);
    shards.forEach((s, idx) => {
      const a = s.angle + t * 0.55;
      const rad = lerp(2.0, 1.55, clamp(corrupt));
      s.mesh.position.set(Math.cos(a) * rad, Math.sin(t * 1.2 + idx) * 0.35, Math.sin(a) * rad);
      s.mesh.lookAt(0, 0, 0);
    });
  };
  return g;
}

/**
 * Scene 5 Hero: 3D Metallic Death Star + Superlaser Dish + Orbiting Starfighters
 */
export function buildDeathStar3D() {
  const g = new THREE.Group();
  const hullMat = new THREE.MeshStandardMaterial({ color: 0x64748b, metalness: 0.82, roughness: 0.36 });
  const trenchMat = new THREE.MeshStandardMaterial({ color: 0x0f172a, metalness: 0.9, roughness: 0.4 });
  const laserMat = new THREE.MeshStandardMaterial({ color: 0x4ade80, emissive: 0x22c55e, emissiveIntensity: 2.0 });

  // Main sphere
  const sphere = new THREE.Mesh(new THREE.SphereGeometry(1.85, 48, 48), hullMat);
  g.add(sphere);

  // Equatorial trench belt
  const trench = new THREE.Mesh(new THREE.TorusGeometry(1.86, 0.065, 12, 96), trenchMat);
  trench.rotation.x = Math.PI / 2;
  g.add(trench);

  // Recessed superlaser concave dish on upper-front hemisphere
  const dishGroup = new THREE.Group();
  const dishRim = new THREE.Mesh(new THREE.TorusGeometry(0.56, 0.055, 16, 48), trenchMat);
  const dishInner = new THREE.Mesh(new THREE.CircleGeometry(0.54, 48), new THREE.MeshStandardMaterial({ color: 0x334155, metalness: 0.85, roughness: 0.3 }));
  const emitter = new THREE.Mesh(new THREE.SphereGeometry(0.11, 24, 24), laserMat);
  emitter.position.z = 0.06;
  dishGroup.add(dishRim, dishInner, emitter);
  dishGroup.position.set(0.55, 0.68, 1.62);
  dishGroup.lookAt(1.6, 2.0, 4.8);
  g.add(dishGroup);

  // Orbiting Rebel starfighter light-trails
  const fighters = [];
  for (let i = 0; i < 3; i++) {
    const f = new THREE.Mesh(
      new THREE.OctahedronGeometry(0.10, 0),
      new THREE.MeshBasicMaterial({ color: i === 0 ? 0xfacc15 : 0x38bdf8 })
    );
    g.add(f);
    fighters.push(f);
  }

  g.userData.update = (t) => {
    g.rotation.y = t * 0.35 - 0.35;
    fighters.forEach((f, i) => {
      const a = t * (1.8 + i * 0.35) + i * 2.1;
      const r = 2.35 + i * 0.22;
      f.position.set(Math.cos(a) * r, Math.sin(a * 1.4) * 0.65, Math.sin(a) * r);
    });
  };
  return g;
}

/**
 * Scene 6 Hero: 3D Emerald Balance Crystal + Expanding Harmonic Rings
 */
export function buildBalanceCore3D() {
  const g = new THREE.Group();
  const coreMat = new THREE.MeshPhysicalMaterial({
    color: 0x6ee7b7,
    emissive: 0x10b981,
    emissiveIntensity: 1.5,
    roughness: 0.08,
    metalness: 0.15,
  });
  const core = new THREE.Mesh(new THREE.IcosahedronGeometry(0.95, 0), coreMat);
  g.add(core);

  const rings = [];
  for (let i = 0; i < 3; i++) {
    const rm = new THREE.MeshStandardMaterial({
      color: i === 0 ? 0x34d399 : 0xfacc15,
      emissive: i === 0 ? 0x059669 : 0xca8a04,
      emissiveIntensity: 0.7,
      metalness: 0.85,
      roughness: 0.2,
    });
    const ring = new THREE.Mesh(new THREE.TorusGeometry(1.55 + i * 0.45, 0.032, 16, 84), rm);
    g.add(ring);
    rings.push(ring);
  }

  g.userData.update = (t) => {
    core.rotation.set(t * 0.7, t * 1.1, 0);
    rings.forEach((r, i) => {
      r.rotation.set(t * (0.5 + i * 0.2), -t * (0.4 + i * 0.25), i * 0.9);
    });
  };
  return g;
}

/**
 * Scene 7 Hero: 3D Force Dyad (Twin Linked Cyan & Crimson Prisms)
 */
export function buildForceDyad3D() {
  const g = new THREE.Group();
  const reyCrystal = new THREE.Mesh(
    new THREE.OctahedronGeometry(0.75, 0),
    new THREE.MeshStandardMaterial({ color: 0xbae6fd, emissive: 0x38bdf8, emissiveIntensity: 1.6, roughness: 0.1 })
  );
  reyCrystal.scale.set(0.75, 1.45, 0.75);

  const kyloCrystal = new THREE.Mesh(
    new THREE.OctahedronGeometry(0.75, 0),
    new THREE.MeshStandardMaterial({ color: 0xfecaca, emissive: 0xef4444, emissiveIntensity: 1.6, roughness: 0.1 })
  );
  kyloCrystal.scale.set(0.75, 1.45, 0.75);

  // Connecting Force dyad energy bridge
  const beam = new THREE.Mesh(
    new THREE.CylinderGeometry(0.055, 0.055, 2.8, 16),
    new THREE.MeshBasicMaterial({ color: 0xfef08a, transparent: true, opacity: 0.78, blending: THREE.AdditiveBlending })
  );
  beam.rotation.z = Math.PI / 2;

  g.add(reyCrystal, kyloCrystal, beam);

  g.userData.update = (t) => {
    const a = t * 1.1;
    reyCrystal.position.set(Math.cos(a) * 1.45, Math.sin(t * 1.4) * 0.25, Math.sin(a) * 1.45);
    kyloCrystal.position.set(-Math.cos(a) * 1.45, -Math.sin(t * 1.4) * 0.25, -Math.sin(a) * 1.45);
    reyCrystal.rotation.y = t * 1.4;
    kyloCrystal.rotation.y = -t * 1.4;
    beam.rotation.y = -a;
    beam.scale.x = 0.8 + 0.35 * Math.sin(t * 6.0);
  };
  return g;
}

/**
 * Scene 8 Hero: 3D Golden Galactic Emblem
 */
export function buildGalacticEmblem3D() {
  const g = new THREE.Group();
  const gold = new THREE.MeshStandardMaterial({
    color: 0xfacc15,
    emissive: 0x854d0e,
    emissiveIntensity: 0.55,
    metalness: 0.92,
    roughness: 0.18,
  });
  const outer = new THREE.Mesh(new THREE.TorusGeometry(1.9, 0.065, 18, 96), gold);
  const inner = new THREE.Mesh(new THREE.TorusGeometry(1.35, 0.04, 16, 72), gold);
  const star = new THREE.Mesh(new THREE.OctahedronGeometry(0.72, 0), gold);
  g.add(outer, inner, star);

  g.userData.update = (t) => {
    outer.rotation.y = t * 0.5;
    inner.rotation.set(t * 0.65, -t * 0.55, 0);
    star.rotation.set(t * 0.9, t * 1.2, 0);
  };
  return g;
}
