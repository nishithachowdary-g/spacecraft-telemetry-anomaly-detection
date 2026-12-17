import { useEffect, useRef, useState } from "react";
import * as THREE from "three";

/**
 * Lightweight Deep-Space 3D environment:
 * - Procedural dark planet with desaturated steel-blue Fresnel atmospheric rim
 * - Orbiting telemetry satellite & subtle orbital ring
 * - Bounded starfield (900 stars) and dust particles (240 points)
 * - Scroll-driven camera & lighting choreography
 * - Graceful CSS fallback when WebGL is unavailable & static mode for prefers-reduced-motion
 */
export function SpaceCanvas() {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const [webglSupported, setWebglSupported] = useState(true);

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    const reducedMotion =
      typeof window !== "undefined" &&
      typeof window.matchMedia === "function" &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({
        antialias: true,
        alpha: true,
        powerPreference: "low-power",
      });
    } catch {
      setWebglSupported(false);
      return;
    }

    const width = window.innerWidth;
    const height = window.innerHeight;
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
    renderer.setSize(width, height);
    renderer.setClearColor(0x000000, 1);
    container.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    scene.fog = new THREE.FogExp2(0x020305, 0.032);

    const camera = new THREE.PerspectiveCamera(45, width / height, 0.1, 120);
    camera.position.set(0, 0.4, 11.5);

    // Subtle deep-space lighting (silver key + steel-blue rim)
    const ambient = new THREE.AmbientLight(0x1b2230, 0.75);
    scene.add(ambient);

    const keyLight = new THREE.DirectionalLight(0xd4d8e0, 1.8);
    keyLight.position.set(7, 4, 6);
    scene.add(keyLight);

    const rimLight = new THREE.DirectionalLight(0x6b8cae, 1.15);
    rimLight.position.set(-8, -3, -5);
    scene.add(rimLight);

    // Planet group positioned slightly right for hero balance
    const planetGroup = new THREE.Group();
    planetGroup.position.set(2.8, -0.3, -1.5);
    scene.add(planetGroup);

    // Procedural dark rocky/charcoal planet surface
    const planetGeo = new THREE.SphereGeometry(2.55, 48, 48);
    const planetMat = new THREE.MeshStandardMaterial({
      color: 0x12161f,
      roughness: 0.88,
      metalness: 0.18,
    });
    const planet = new THREE.Mesh(planetGeo, planetMat);
    planetGroup.add(planet);

    // Subtle geodesic latitude/longitude wireframe overlay for aerospace telemetry feel
    const gridGeo = new THREE.SphereGeometry(2.565, 28, 20);
    const gridMat = new THREE.MeshBasicMaterial({
      color: 0x6b8cae,
      wireframe: true,
      transparent: true,
      opacity: 0.075,
    });
    const planetGrid = new THREE.Mesh(gridGeo, gridMat);
    planetGroup.add(planetGrid);

    // Fresnel atmospheric rim shader (restrained steel-blue)
    const atmoGeo = new THREE.SphereGeometry(2.74, 48, 48);
    const atmoMat = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      side: THREE.BackSide,
      uniforms: {
        uColor: { value: new THREE.Color(0x6b8cae) },
        uIntensity: { value: 0.65 },
      },
      vertexShader: `
        varying vec3 vNormal;
        varying vec3 vViewDir;
        void main() {
          vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
          vNormal = normalize(normalMatrix * normal);
          vViewDir = normalize(-mvPosition.xyz);
          gl_Position = projectionMatrix * mvPosition;
        }
      `,
      fragmentShader: `
        uniform vec3 uColor;
        uniform float uIntensity;
        varying vec3 vNormal;
        varying vec3 vViewDir;
        void main() {
          float rim = 1.0 - max(0.0, dot(vNormal, -vViewDir));
          float alpha = pow(rim, 3.4) * uIntensity;
          gl_FragColor = vec4(uColor, alpha);
        }
      `,
    });
    const atmosphere = new THREE.Mesh(atmoGeo, atmoMat);
    planetGroup.add(atmosphere);

    // Orbital ring
    const ringGeo = new THREE.TorusGeometry(3.85, 0.012, 8, 120);
    const ringMat = new THREE.MeshBasicMaterial({
      color: 0x8ba6c4,
      transparent: true,
      opacity: 0.22,
    });
    const orbitRing = new THREE.Mesh(ringGeo, ringMat);
    orbitRing.rotation.x = Math.PI * 0.42;
    orbitRing.rotation.y = Math.PI * 0.12;
    planetGroup.add(orbitRing);

    // Orbiting spacecraft / satellite
    const satGroup = new THREE.Group();
    const satBodyGeo = new THREE.OctahedronGeometry(0.11, 0);
    const satBodyMat = new THREE.MeshStandardMaterial({
      color: 0xd4d8e0,
      metalness: 0.8,
      roughness: 0.25,
    });
    const satBody = new THREE.Mesh(satBodyGeo, satBodyMat);
    const panelGeo = new THREE.BoxGeometry(0.46, 0.012, 0.14);
    const panelMat = new THREE.MeshStandardMaterial({
      color: 0x4f6d8f,
      metalness: 0.6,
      roughness: 0.3,
    });
    const panels = new THREE.Mesh(panelGeo, panelMat);
    satGroup.add(satBody, panels);
    planetGroup.add(satGroup);

    // Distant starfield (bounded to 900 points for 8 GB RAM / CPU efficiency)
    const starCount = 900;
    const starPos = new Float32Array(starCount * 3);
    for (let i = 0; i < starCount; i++) {
      starPos[i * 3] = (Math.random() - 0.5) * 80;
      starPos[i * 3 + 1] = (Math.random() - 0.5) * 60;
      starPos[i * 3 + 2] = -Math.random() * 45 - 4;
    }
    const starGeo = new THREE.BufferGeometry();
    starGeo.setAttribute("position", new THREE.BufferAttribute(starPos, 3));
    const starMat = new THREE.PointsMaterial({
      color: 0xd4d8e0,
      size: 0.07,
      transparent: true,
      opacity: 0.65,
    });
    const stars = new THREE.Points(starGeo, starMat);
    scene.add(stars);

    // Subtle foreground dust particles (240 points)
    const dustCount = 240;
    const dustPos = new Float32Array(dustCount * 3);
    for (let i = 0; i < dustCount; i++) {
      dustPos[i * 3] = (Math.random() - 0.5) * 24;
      dustPos[i * 3 + 1] = (Math.random() - 0.5) * 18;
      dustPos[i * 3 + 2] = (Math.random() - 0.5) * 10;
    }
    const dustGeo = new THREE.BufferGeometry();
    dustGeo.setAttribute("position", new THREE.BufferAttribute(dustPos, 3));
    const dustMat = new THREE.PointsMaterial({
      color: 0x8ba6c4,
      size: 0.04,
      transparent: true,
      opacity: 0.35,
    });
    const dust = new THREE.Points(dustGeo, dustMat);
    scene.add(dust);

    let scrollProgress = 0;
    const updateScroll = () => {
      const maxScroll = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
      scrollProgress = Math.min(1, Math.max(0, window.scrollY / maxScroll));
    };
    window.addEventListener("scroll", updateScroll, { passive: true });
    updateScroll();

    const onResize = () => {
      const w = window.innerWidth;
      const h = window.innerHeight;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    };
    window.addEventListener("resize", onResize);

    let rafId = 0;
    let elapsed = 0;
    let lastTime = performance.now();

    const renderFrame = (now: number) => {
      const dt = Math.min(0.05, (now - lastTime) / 1000);
      lastTime = now;
      if (!reducedMotion) {
        elapsed += dt;
      }

      // Scroll-driven camera choreography
      const targetCamZ = 11.5 - scrollProgress * 2.6;
      const targetCamY = 0.4 - scrollProgress * 1.4;
      const targetCamX = -scrollProgress * 1.1;
      camera.position.x += (targetCamX - camera.position.x) * 0.08;
      camera.position.y += (targetCamY - camera.position.y) * 0.08;
      camera.position.z += (targetCamZ - camera.position.z) * 0.08;
      camera.lookAt(1.2 - scrollProgress * 0.8, -0.2 - scrollProgress * 0.5, -1.5);

      // Dynamic lighting shift with scroll
      keyLight.position.x = 7 - scrollProgress * 5;
      atmoMat.uniforms.uIntensity.value = 0.65 + scrollProgress * 0.25;

      // Planet & satellite motion
      planet.rotation.y = elapsed * 0.06 + scrollProgress * 1.2;
      planetGrid.rotation.y = planet.rotation.y;
      const orbitAngle = elapsed * 0.35 + scrollProgress * 2.0;
      satGroup.position.set(
        Math.cos(orbitAngle) * 3.85,
        Math.sin(orbitAngle) * 0.75,
        Math.sin(orbitAngle) * 3.85
      );
      satGroup.rotation.y = -orbitAngle;

      stars.rotation.y = elapsed * 0.008 + scrollProgress * 0.08;
      dust.rotation.y = -elapsed * 0.015;

      renderer.render(scene, camera);
      if (!reducedMotion) {
        rafId = window.requestAnimationFrame(renderFrame);
      }
    };

    if (reducedMotion) {
      renderFrame(performance.now());
    } else {
      rafId = window.requestAnimationFrame(renderFrame);
    }

    return () => {
      window.cancelAnimationFrame(rafId);
      window.removeEventListener("scroll", updateScroll);
      window.removeEventListener("resize", onResize);
      planetGeo.dispose();
      planetMat.dispose();
      gridGeo.dispose();
      gridMat.dispose();
      atmoGeo.dispose();
      atmoMat.dispose();
      ringGeo.dispose();
      ringMat.dispose();
      satBodyGeo.dispose();
      satBodyMat.dispose();
      panelGeo.dispose();
      panelMat.dispose();
      starGeo.dispose();
      starMat.dispose();
      dustGeo.dispose();
      dustMat.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
    };
  }, []);

  if (!webglSupported) {
    return (
      <div
        aria-hidden="true"
        className="pointer-events-none fixed inset-0 z-0 bg-[radial-gradient(ellipse_at_75%_35%,rgba(107,140,174,0.14)_0%,rgba(11,13,18,0.92)_45%,#000000_100%)]"
      />
    );
  }

  return (
    <div
      ref={mountRef}
      aria-hidden="true"
      className="pointer-events-none fixed inset-0 z-0 opacity-95"
    />
  );
}
