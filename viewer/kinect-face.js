/* <kinect-face> — your Kinect head scan as a web component.
 *
 *   <script type="importmap">{"imports":{
 *     "three":"https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js",
 *     "three/addons/":"https://cdn.jsdelivr.net/npm/three@0.160.0/examples/jsm/"}}</script>
 *   <script type="module" src="kinect-face.js"></script>
 *   <kinect-face src="face.glb" style="width:100%;height:80vh"></kinect-face>
 *
 * Attributes
 *   src      the face.glb that build.bat made
 *   mode     hover (default: your face in colour, a lens shows the infrared points where the mouse is)
 *            | points (all infrared points) | wire | colour
 *   scatter  0..1 to break the head into points, or "scroll" to scatter as the page scrolls past it
 *   follow   window (default: the head turns towards the mouse anywhere on the page) | element
 *   lens     lens radius as a fraction of the element's smaller side (default 0.17)
 * Events: "load" (detail: {triangles, texture, infrared}), "error".
 * Pauses itself while off screen; honours prefers-reduced-motion.
 */
import * as THREE from 'three';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
import {MeshSurfaceSampler} from 'three/addons/math/MeshSurfaceSampler.js';

const N_POINTS = 90000;
const RED = new THREE.Color(1, 0.18, 0.3);

class KinectFace extends HTMLElement {
  static get observedAttributes() { return ['src', 'mode', 'scatter', 'lens']; }

  constructor() {
    super();
    const root = this.attachShadow({mode: 'open'});
    root.innerHTML = `<style>:host{display:block;position:relative;min-height:200px}
      canvas{position:absolute;inset:0;width:100%;height:100%;display:block;outline:none}</style>`;
    this.mode = 'hover';
    this.scatterTarget = 0;
    this._scatter = 0;
    this._lensFrac = 0.17;
    this._lensR = 0;
    this._lensPos = new THREE.Vector2(-1e4, -1e4);
    this._mouse = new THREE.Vector2();
    this._look = new THREE.Vector2();
    this._px = -1e4; this._py = -1e4; this._over = false;
    this._visible = true;
    this._reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
  }

  connectedCallback() {
    const DPR = this._dpr = Math.min(devicePixelRatio, 2);
    const r = this._renderer = new THREE.WebGLRenderer({antialias: true, alpha: true});
    r.setPixelRatio(DPR);
    r.setClearColor(0x000000, 0);
    this.shadowRoot.appendChild(r.domElement);
    const scene = this._scene = new THREE.Scene();
    this._cam = new THREE.PerspectiveCamera(30, 1, 0.01, 10);
    this._cam.position.set(0, -0.04, 0.95);
    scene.add(new THREE.HemisphereLight(0xffffff, 0x202020, 1.5));
    const key = new THREE.DirectionalLight(0xffffff, 2.0); key.position.set(0.6, 0.8, 1); scene.add(key);
    const rim = new THREE.DirectionalLight(0xff2e4d, 1.4); rim.position.set(-1, 0.3, -0.6); scene.add(rim);
    this._rig = new THREE.Group(); scene.add(this._rig);
    this._uLens = {value: new THREE.Vector3(-1e4, -1e4, 0)};
    this._pointMat = new THREE.ShaderMaterial({
      transparent: true, depthWrite: false, depthTest: true,
      uniforms: {uScatter: {value: 0}, uTime: {value: 0}, uSize: {value: 1.8 * DPR}, uLens: this._uLens},
      vertexShader: `attribute vec3 aNormal;attribute float aIR;attribute float aRand;uniform float uScatter,uTime,uSize;
        varying float vI;varying float vA;varying float vR;
        void main(){vec3 p=position;float s=uScatter*uScatter;
          p+=aNormal*s*(0.05+aRand*0.35)+vec3(sin(aRand*40.+uTime),cos(aRand*31.+uTime*.8),sin(aRand*17.-uTime*.6))*s*0.08;
          p+=aNormal*0.0012*sin(uTime*2.+aRand*6.2831);
          vI=aIR;vA=1.-s*.6;vR=clamp(s*aRand*1.5,0.,1.);
          vec4 mv=modelViewMatrix*vec4(p,1.);gl_Position=projectionMatrix*mv;gl_PointSize=uSize*(0.7+aIR*0.6)/-mv.z;}`,
      fragmentShader: `uniform vec3 uLens;varying float vI;varying float vA;varying float vR;
        void main(){if(distance(gl_FragCoord.xy,uLens.xy)>uLens.z)discard;vec2 d=gl_PointCoord-.5;if(dot(d,d)>.25)discard;
          vec3 c=vec3(.08+vI*.85);c=mix(c,vec3(1.,.18,.3),vR);gl_FragColor=vec4(c,vA);}`,
    });
    this._onMove = e => this._move(e);
    this._onLeave = () => { this._over = false; };
    const target = this.getAttribute('follow') === 'element' ? this : window;
    target.addEventListener('pointermove', this._onMove);
    this.addEventListener('pointerleave', this._onLeave);
    this._ro = new ResizeObserver(() => this._resize());
    this._ro.observe(this);
    this._io = new IntersectionObserver(es => { this._visible = es[0].isIntersecting; });
    this._io.observe(this);
    this._clock = new THREE.Clock();
    r.setAnimationLoop(() => this._frame());
    this._resize();
    if (this.getAttribute('src')) this.load(this.getAttribute('src'));
  }

  disconnectedCallback() {
    const target = this.getAttribute('follow') === 'element' ? this : window;
    target.removeEventListener('pointermove', this._onMove);
    this.removeEventListener('pointerleave', this._onLeave);
    this._ro && this._ro.disconnect();
    this._io && this._io.disconnect();
    if (this._renderer) { this._renderer.setAnimationLoop(null); this._renderer.dispose(); this._renderer.domElement.remove(); }
    this._clear();
  }

  attributeChangedCallback(name, old, val) {
    if (name === 'src' && this._renderer && val && val !== old) this.load(val);
    if (name === 'mode') this.setMode(val || 'hover');
    if (name === 'scatter') this.scatterTarget = val === 'scroll' ? 'scroll' : Math.max(0, Math.min(1, +val || 0));
    if (name === 'lens') this._lensFrac = +val || 0.17;
  }

  set scatter(v) { this.scatterTarget = Math.max(0, Math.min(1, +v || 0)); }
  get scatter() { return this._scatter; }

  /* load a URL, an ArrayBuffer or a File */
  async load(what) {
    try {
      let buf;
      if (what instanceof ArrayBuffer) buf = what;
      else if (what && what.arrayBuffer) buf = await what.arrayBuffer();
      else {
        const res = await fetch(what);
        if (!res.ok) throw new Error(`${what}: HTTP ${res.status}`);
        buf = await res.arrayBuffer();
      }
      const gltf = await new Promise((ok, bad) => new GLTFLoader().parse(buf, '', ok, bad));
      this._use(gltf);
    } catch (err) {
      this.dispatchEvent(new CustomEvent('error', {detail: err}));
    }
  }

  setMode(m) {
    const was = this.mode;
    this.mode = ['hover', 'points', 'wire', 'colour'].includes(m) ? m : 'hover';
    if (was === 'points' && this.mode !== 'points') this._lensR = 0;  // don't shrink from full screen, start fresh
    if (!this._colour) return;
    this._colour.visible = this.mode === 'hover' || this.mode === 'colour';
    this._wire.visible = this.mode === 'wire';
    this._points.visible = this.mode === 'hover' || this.mode === 'points';
  }

  _clear() {
    for (const o of [this._occ, this._colour, this._wire, this._points]) {
      if (!o) continue;
      this._rig.remove(o);
      o.geometry && o.geometry !== this._geo && o.geometry.dispose();
      if (o.material && o.material !== this._pointMat) o.material.dispose();
    }
    this._geo && this._geo.dispose();
    this._occ = this._colour = this._wire = this._points = this._geo = null;
  }

  _lensify(mat) { // colour surface: cut a hole where the lens is, with a thin red ring on the face
    const u = this._uLens, ring = (2.5 * this._dpr).toFixed(1);
    mat.onBeforeCompile = sh => {
      sh.uniforms.uLens = u;
      sh.fragmentShader = 'uniform vec3 uLens;\n' + sh.fragmentShader.replace('#include <dithering_fragment>',
        `#include <dithering_fragment>
         float ld=distance(gl_FragCoord.xy,uLens.xy);
         if(ld<uLens.z)discard;
         if(uLens.z>1.0&&ld<uLens.z+${ring})gl_FragColor=vec4(${RED.r.toFixed(3)},${RED.g.toFixed(3)},${RED.b.toFixed(3)},1.);`);
    };
    return mat;
  }

  _use(gltf) {
    this._clear();
    let mesh = null;
    gltf.scene.traverse(o => { if (o.isMesh && !mesh) mesh = o; });
    if (!mesh) throw new Error('no mesh in that file');
    mesh.updateWorldMatrix(true, false);
    const g = this._geo = mesh.geometry.clone().applyMatrix4(mesh.matrixWorld);
    g.computeBoundingBox();
    const bb = g.boundingBox;
    g.translate(-(bb.min.x + bb.max.x) / 2, -(bb.max.y - 0.12), -(bb.min.z + bb.max.z) / 2);
    g.computeBoundingSphere();
    if (!g.attributes.normal) g.computeVertexNormals();
    const hasCol = !!g.attributes.color, irAttr = g.attributes._ir;
    const photo = mesh.material && mesh.material.map ? mesh.material.map : null;
    this._occ = new THREE.Mesh(g, new THREE.MeshBasicMaterial({colorWrite: false, polygonOffset: true, polygonOffsetFactor: 2, polygonOffsetUnits: 2}));
    this._occ.renderOrder = 0;
    this._colour = new THREE.Mesh(g, this._lensify(new THREE.MeshStandardMaterial(photo
      ? {map: photo, roughness: .75, metalness: 0}
      : {vertexColors: hasCol, color: hasCol ? 0xffffff : 0xd9d9d9, roughness: .8, metalness: 0})));
    this._colour.renderOrder = 1;
    this._wire = new THREE.Mesh(g, new THREE.MeshBasicMaterial({color: 0xffffff, wireframe: true, transparent: true, opacity: .28}));
    this._wire.renderOrder = 2;
    // infrared points: brightness from the _IR layer (or the colour's brightness without one)
    const sg = new THREE.BufferGeometry();
    sg.setAttribute('position', g.attributes.position);
    sg.setAttribute('normal', g.attributes.normal);
    sg.setIndex(g.index);
    const src = irAttr || g.attributes.color;
    if (src) {
      const n = g.attributes.position.count, arr = new Float32Array(n * 3);
      for (let i = 0; i < n; i++) {
        const v = irAttr ? src.getX(i) : (0.3 * src.getX(i) + 0.59 * src.getY(i) + 0.11 * src.getZ(i));
        arr[i * 3] = arr[i * 3 + 1] = arr[i * 3 + 2] = v;
      }
      sg.setAttribute('color', new THREE.BufferAttribute(arr, 3));
    }
    const s = new MeshSurfaceSampler(new THREE.Mesh(sg)).build();
    const pos = new Float32Array(N_POINTS * 3), nor = new Float32Array(N_POINTS * 3), ir = new Float32Array(N_POINTS), rnd = new Float32Array(N_POINTS);
    const p = new THREE.Vector3(), nn = new THREE.Vector3(), cc = new THREE.Color(0.8, 0.8, 0.8);
    for (let i = 0; i < N_POINTS; i++) {
      s.sample(p, nn, src ? cc : undefined);
      p.toArray(pos, i * 3); nn.toArray(nor, i * 3); ir[i] = src ? cc.r : 0.8; rnd[i] = Math.random();
    }
    sg.dispose();
    const pg = new THREE.BufferGeometry();
    pg.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    pg.setAttribute('aNormal', new THREE.BufferAttribute(nor, 3));
    pg.setAttribute('aIR', new THREE.BufferAttribute(ir, 1));
    pg.setAttribute('aRand', new THREE.BufferAttribute(rnd, 1));
    this._points = new THREE.Points(pg, this._pointMat);
    this._points.renderOrder = 3;
    this._rig.add(this._occ, this._colour, this._wire, this._points);
    this.setMode(this.getAttribute('mode') || this.mode);
    const triangles = g.index ? g.index.count / 3 : g.attributes.position.count / 3;
    this.dispatchEvent(new CustomEvent('load', {detail: {triangles, texture: !!photo, infrared: !!irAttr, colour: hasCol}}));
  }

  _move(e) {
    const rc = this.getBoundingClientRect();
    if (this.getAttribute('follow') === 'element') this._mouse.set((e.clientX - rc.left) / rc.width * 2 - 1, (e.clientY - rc.top) / rc.height * 2 - 1);
    else this._mouse.set(e.clientX / innerWidth * 2 - 1, e.clientY / innerHeight * 2 - 1);
    this._px = e.clientX - rc.left; this._py = e.clientY - rc.top;
    const inside = this._px >= 0 && this._py >= 0 && this._px <= rc.width && this._py <= rc.height;
    if (this._occ && inside) {
      const ndc = new THREE.Vector2(this._px / rc.width * 2 - 1, -(this._py / rc.height * 2 - 1));
      const ray = new THREE.Raycaster();
      ray.setFromCamera(ndc, this._cam);
      this._over = ray.intersectObject(this._occ, false).length > 0;
    } else this._over = false;
  }

  _resize() {
    const w = Math.max(1, this.clientWidth), h = Math.max(1, this.clientHeight);
    this._renderer.setSize(w, h, false);
    this._cam.aspect = w / h;
    this._cam.updateProjectionMatrix();
  }

  _frame() {
    if (!this._visible || !this._points) return;
    const t = this._clock.getElapsedTime(), DPR = this._dpr, rc = this.getBoundingClientRect();
    this._look.lerp(this._mouse, this._reduced ? 1 : 0.06);
    this._rig.rotation.y = this._look.x * 0.6;
    this._rig.rotation.x = this._look.y * 0.3;
    this._rig.position.y = this._reduced ? 0 : Math.sin(t * 1.2) * 0.003;
    let target = this.scatterTarget;
    if (target === 'scroll') target = Math.max(0, Math.min(1, -rc.top / Math.max(1, rc.height)));
    this._scatter += (target - this._scatter) * (this._reduced ? 1 : 0.08);
    this._pointMat.uniforms.uScatter.value = this._scatter;
    this._pointMat.uniforms.uTime.value = this._reduced ? 0 : t;
    const small = Math.min(rc.width, rc.height) * DPR;
    this._lensTarget = this.mode === 'points' ? 1e5
      : (this.mode === 'hover' && (this._over || this._scatter > 0.05) ? small * this._lensFrac * (1 + this._scatter * 4) : 0);
    this._lensR += (this._lensTarget - this._lensR) * (this._reduced ? 1 : (this._lensTarget > this._lensR ? 0.14 : 0.1));
    const want = new THREE.Vector2(this._px * DPR, (rc.height - this._py) * DPR);
    if (this._lensPos.x < -1e3) this._lensPos.copy(want);
    this._lensPos.lerp(want, this._reduced ? 1 : 0.25);
    this._uLens.value.set(this._lensPos.x, this._lensPos.y, this.mode === 'colour' || this.mode === 'wire' ? 0 : this._lensR);
    this._renderer.render(this._scene, this._cam);
  }
}

customElements.define('kinect-face', KinectFace);
export default KinectFace;
