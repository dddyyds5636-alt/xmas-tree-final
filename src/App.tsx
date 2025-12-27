import { useState, useEffect, useRef, useMemo, Suspense } from 'react'; // 删除 React
import * as THREE from 'three';
import { Canvas, useFrame, useThree } from '@react-three/fiber';
import { Environment, useTexture, Html } from '@react-three/drei';
import { EffectComposer, Bloom, Vignette } from '@react-three/postprocessing';
import { easing } from 'maath';
import { create } from 'zustand';
import Webcam from 'react-webcam';

// --- AI 依赖 ---
import * as tf from '@tensorflow/tfjs';
import * as handPoseDetection from '@tensorflow-models/hand-pose-detection';
import '@tensorflow/tfjs-backend-webgl';

// --- 配置 ---
const USER_PHOTOS = [
  'https://i.postimg.cc/nLQRSjrL/12bb9ef1c5dba614d26cd9b0a133f75a.jpg',
  'https://i.postimg.cc/tgVSvZTf/4E4C2FFC-DD52-49BD-B267-93A6717BFFBB.jpg',
  'https://i.postimg.cc/5tF7KYy0/5d184a757d789eb894a9d8ebdd5864f8.jpg',
  'https://i.postimg.cc/N0rJC9FF/cb6be69a7ac6eea31d2fdb7cde987cbd.jpg',
  'https://i.postimg.cc/Bv1Y7L6z/D73F21E0-D7C8-41D0-AA28-01A1F13580B1.jpg',
  'https://i.postimg.cc/htYZ0bDq/Full-Size-Render.jpg',
  'https://i.postimg.cc/7LTstGhD/IMG-4095.jpg',
  'https://i.postimg.cc/SKzT12Rp/IMG-4306.jpg',
  'https://i.postimg.cc/jjJg3w2R/IMG-4494.jpg',
  'https://i.postimg.cc/6QGjb2q6/d7e52d95d5ee9958106fe528dc2df81f.jpg',
];

type AppMode = 'TREE' | 'CHAOS' | 'GALLERY';

interface TreeState {
  mode: AppMode;
  handPosition: { x: number; y: number };
  aiStatus: string;
  debugValue: string;
  cycleMode: () => void;
  setMode: (m: AppMode) => void;
  setHandPosition: (x: number, y: number) => void;
  setAiStatus: (status: string) => void;
  setDebugValue: (val: string) => void;
}

const useTreeStore = create<TreeState>((set) => ({
  mode: 'TREE',
  handPosition: { x: 0, y: 0 },
  aiStatus: 'Initializing...',
  debugValue: '-',
  cycleMode: () =>
    set((s) => ({
      mode:
        s.mode === 'TREE' ? 'GALLERY' : s.mode === 'GALLERY' ? 'CHAOS' : 'TREE',
    })),
  setMode: (mode) => set({ mode }),
  setHandPosition: (x, y) => set({ handPosition: { x, y } }),
  setAiStatus: (status) => set({ aiStatus: status }),
  setDebugValue: (val) => set({ debugValue: val }),
}));

// --- 1. 手势识别 ---

const HandController = () => {
  const webcamRef = useRef<Webcam>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const setMode = useTreeStore((state) => state.setMode);
  const setHandPosition = useTreeStore((state) => state.setHandPosition);
  const setAiStatus = useTreeStore((state) => state.setAiStatus);
  const setDebugValue = useTreeStore((state) => state.setDebugValue);

  const drawHand = (keypoints: any[], ctx: CanvasRenderingContext2D) => {
    ctx.clearRect(0, 0, ctx.canvas.width, ctx.canvas.height);
    const fingers = [
      [0, 1, 2, 3, 4],
      [0, 5, 6, 7, 8],
      [0, 9, 10, 11, 12],
      [0, 13, 14, 15, 16],
      [0, 17, 18, 19, 20],
    ];
    ctx.strokeStyle = '#00ff00';
    ctx.lineWidth = 4;
    fingers.forEach((f) => {
      ctx.beginPath();
      f.forEach((id, i) =>
        i === 0
          ? ctx.moveTo(keypoints[id].x, keypoints[id].y)
          : ctx.lineTo(keypoints[id].x, keypoints[id].y)
      );
      ctx.stroke();
    });
  };

  useEffect(() => {
    let detector: handPoseDetection.HandDetector;
    let isCancelled = false;

    const run = async () => {
      try {
        setAiStatus('Loading AI...');
        await tf.ready();
        const model = handPoseDetection.SupportedModels.MediaPipeHands;
        detector = await handPoseDetection.createDetector(model, {
          runtime: 'tfjs',
          modelType: 'lite',
          maxHands: 1,
        } as any);
        if (!isCancelled) {
          setAiStatus('AI Ready!');
          detect();
        }
      } catch (e) {
        console.warn(e);
        setAiStatus('Use Mouse Click');
      }
    };

    const detect = async () => {
      if (isCancelled) return;
      if (webcamRef.current?.video?.readyState === 4) {
        const video = webcamRef.current.video;
        const { videoWidth: vw, videoHeight: vh } = video;
        video.width = vw;
        video.height = vh;
        if (canvasRef.current) {
          canvasRef.current.width = vw;
          canvasRef.current.height = vh;
        }

        try {
          const hands = await detector.estimateHands(video);
          if (hands.length > 0) {
            const hand = hands[0];
            const kp = hand.keypoints;
            if (canvasRef.current)
              drawHand(kp, canvasRef.current.getContext('2d')!);

            const wrist = kp[0];
            const isExtended = (tipIdx: number, mcpIdx: number) => {
              const tipDist = Math.hypot(
                kp[tipIdx].x - wrist.x,
                kp[tipIdx].y - wrist.y
              );
              const mcpDist = Math.hypot(
                kp[mcpIdx].x - wrist.x,
                kp[mcpIdx].y - wrist.y
              );
              return tipDist / mcpDist > 1.3;
            };

            const indexOpen = isExtended(8, 5);
            const middleOpen = isExtended(12, 9);
            const ringOpen = isExtended(16, 13);
            const pinkyOpen = isExtended(20, 17);

            let currentMode: AppMode = 'TREE';

            if (indexOpen && middleOpen && ringOpen && pinkyOpen) {
              currentMode = 'CHAOS';
              setDebugValue('🖐 CHAOS');
            } else if (indexOpen && !middleOpen && !ringOpen && !pinkyOpen) {
              currentMode = 'GALLERY';
              setDebugValue('☝️ GALLERY');
            } else {
              currentMode = 'TREE';
              setDebugValue('✊ TREE');
            }

            setMode(currentMode);
            setAiStatus('Detected!');
            setHandPosition((kp[0].x / vw) * 2 - 1, -(kp[0].y / vh) * 2 + 1);
          } else {
            setDebugValue('-');
            if (canvasRef.current)
              canvasRef.current.getContext('2d')?.clearRect(0, 0, vw, vh);
          }
        } catch (e) {
          /* ignore */
        }
      }
      requestAnimationFrame(detect);
    };
    run();
    return () => {
      isCancelled = true;
    };
  }, [setMode, setHandPosition, setAiStatus, setDebugValue]);

  return (
    <div className="absolute bottom-5 right-5 z-50 flex flex-col items-end pointer-events-none">
      <div className="bg-black/80 text-green-400 px-3 py-1 mb-2 rounded font-mono text-xs border border-green-600/50 flex flex-col items-end">
        <span className="text-yellow-400 font-bold text-lg">
          {useTreeStore((s) => s.debugValue)}
        </span>
        <span className="text-gray-400 scale-90 origin-right">
          {useTreeStore((s) => s.aiStatus)}
        </span>
      </div>
      <div
        className="relative border-2 border-yellow-500 rounded-lg overflow-hidden bg-black shadow-[0_0_20px_rgba(255,215,0,0.3)] pointer-events-auto"
        style={{ width: '240px', height: '180px' }}
      >
        <Webcam
          ref={webcamRef}
          className="absolute top-0 left-0 w-full h-full object-cover transform -scale-x-100"
        />
        <canvas
          ref={canvasRef}
          className="absolute top-0 left-0 w-full h-full object-cover transform -scale-x-100"
        />
      </div>
    </div>
  );
};

// --- 2. 视觉组件 ---

const GoldMaterial = new THREE.MeshStandardMaterial({
  color: '#FFD700',
  roughness: 0.15,
  metalness: 1.0,
  emissive: '#FFD700',
  emissiveIntensity: 0.1,
});

// 新增：飘落的雪花系统
const Snow = () => {
  const count = 400;
  const mesh = useRef<THREE.Points>(null);

  const [positions] = useState(() => {
    const pos = new Float32Array(count * 3);
    for (let i = 0; i < count; i++) {
      pos[i * 3] = (Math.random() - 0.5) * 30; // x
      pos[i * 3 + 1] = Math.random() * 20; // y
      pos[i * 3 + 2] = (Math.random() - 0.5) * 30; // z
    }
    return pos;
  });

  useFrame((state, delta) => {
    if (!mesh.current) return;
    const posAttr = mesh.current.geometry.attributes
      .position as THREE.BufferAttribute;
    for (let i = 0; i < count; i++) {
      let y = posAttr.array[i * 3 + 1];
      y -= delta * (1 + Math.random());
      if (y < -10) y = 15;

      posAttr.array[i * 3] += Math.sin(state.clock.elapsedTime + i) * 0.01;
      posAttr.array[i * 3 + 1] = y;
    }
    posAttr.needsUpdate = true;
  });

  return (
    <points ref={mesh}>
      <bufferGeometry>
        <bufferAttribute
          attach="attributes-position"
          count={count}
          array={positions}
          itemSize={3}
        />
      </bufferGeometry>
      <pointsMaterial
        size={0.1}
        color="#ffffff"
        transparent
        opacity={0.6}
        blending={THREE.AdditiveBlending}
        depthWrite={false}
      />
    </points>
  );
};

const Polaroid = ({ url, treePos, chaosPos, baseGalleryAngle }: any) => {
  const mesh = useRef<THREE.Group>(null);
  // @ts-ignore
  const texture = useTexture(url) as THREE.Texture;
  const mode = useTreeStore((s) => s.mode);
  const handPos = useTreeStore((s) => s.handPosition);
  const { camera } = useThree();

  const randomRot = useMemo(
    () =>
      new THREE.Euler(
        (Math.random() - 0.5) * 0.5,
        (Math.random() - 0.5) * 0.5,
        (Math.random() - 0.5) * 0.5
      ),
    []
  );

  useFrame((_state, delta) => {
    if (!mesh.current) return;

    let target = treePos;

    if (mode === 'CHAOS') {
      target = chaosPos;
      mesh.current.rotation.x += delta;
      mesh.current.rotation.y += delta;
      easing.damp3(mesh.current.position, target, 0.5, delta);
    } else if (mode === 'GALLERY') {
      const rotationOffset = handPos.x * Math.PI;
      const radius = 10 - handPos.y * 4;

      const angle = baseGalleryAngle + rotationOffset;

      const gx = radius * Math.sin(angle);
      const gy = handPos.y * 2;
      const gz = radius * Math.cos(angle);

      const galleryPos = new THREE.Vector3(gx, gy, gz);

      easing.damp3(mesh.current.position, galleryPos, 0.4, delta);

      const lookAtTarget = new THREE.Quaternion();
      mesh.current.lookAt(camera.position);
      lookAtTarget.copy(mesh.current.quaternion);
      mesh.current.rotation.set(randomRot.x, randomRot.y, randomRot.z);
      easing.dampQ(mesh.current.quaternion, lookAtTarget, 0.2, delta);
    } else {
      easing.damp3(mesh.current.position, target, 0.5, delta);
      easing.dampE(
        mesh.current.rotation,
        [randomRot.x, -treePos.x * 0.5, randomRot.z],
        0.5,
        delta
      );
    }
  });

  return (
    <group ref={mesh}>
      <mesh>
        <boxGeometry args={[1.2, 1.5, 0.05]} />
        <meshStandardMaterial color="#eeeeee" roughness={0.8} />
      </mesh>
      <mesh position={[0, 0.15, 0.03]}>
        <planeGeometry args={[1, 1]} />
        <meshBasicMaterial map={texture} toneMapped={false} />
      </mesh>
      {/* 修复：将 rotation 属性从 cylinderGeometry 移到 mesh 上 */}
      <mesh position={[0, 0.7, 0]} rotation={[0, 0, Math.PI / 2]}>
        <cylinderGeometry args={[0.05, 0.05, 0.2, 16]} />
        <primitive object={GoldMaterial} />
      </mesh>
    </group>
  );
};

const Ornaments = ({ count = 100 }) => {
  const mode = useTreeStore((s) => s.mode);
  const data = useMemo(
    () =>
      Array.from({ length: count }).map((_, i) => ({
        treePos: new THREE.Vector3(
          4 *
            (1 - (Math.random() * 12) / 12) *
            Math.cos(Math.random() * Math.PI * 2),
          Math.random() * 12 - 6,
          4 *
            (1 - (Math.random() * 12) / 12) *
            Math.sin(Math.random() * Math.PI * 2)
        ),
        chaosPos: new THREE.Vector3(
          (Math.random() - 0.5) * 20,
          (Math.random() - 0.5) * 20,
          (Math.random() - 0.5) * 20
        ),
        galleryPos: new THREE.Vector3(
          12 * Math.cos((i / count) * Math.PI * 2),
          (Math.random() - 0.5) * 5,
          12 * Math.sin((i / count) * Math.PI * 2)
        ),
        color: i % 2 === 0 ? '#FFD700' : i % 3 === 0 ? '#ff0040' : '#ffffff',
        scale: 0.2 + Math.random() * 0.2,
      })),
    [count]
  );

  return (
    <group>
      {data.map((item, i) => (
        <OrnamentItem key={i} item={item} mode={mode} />
      ))}
    </group>
  );
};

const OrnamentItem = ({ item, mode }: any) => {
  const ref = useRef<THREE.Mesh>(null);
  useFrame((_state, delta) => {
    if (!ref.current) return;
    let target = item.treePos;
    if (mode === 'CHAOS') target = item.chaosPos;
    if (mode === 'GALLERY') target = item.galleryPos;
    easing.damp3(
      ref.current.position,
      target,
      0.6 + Math.random() * 0.2,
      delta
    );
  });
  return (
    <mesh ref={ref} scale={item.scale}>
      <sphereGeometry args={[1, 16, 16]} />
      <meshStandardMaterial
        color={item.color}
        metalness={0.9}
        roughness={0.1}
      />
    </mesh>
  );
};

const Foliage = () => {
  const count = 3000;
  const mode = useTreeStore((s) => s.mode);
  const [positions, treePos, chaosPos, galleryPos] = useMemo(() => {
    const pos = new Float32Array(count * 3);
    const tree = new Float32Array(count * 3);
    const chaos = new Float32Array(count * 3);
    const gallery = new Float32Array(count * 3);
    for (let i = 0; i < count; i++) {
      // Tree
      const h = Math.random() * 12;
      const r = 4 * (1 - h / 12) * Math.sqrt(Math.random());
      const theta = Math.random() * Math.PI * 2;
      tree[i * 3] = r * Math.cos(theta);
      tree[i * 3 + 1] = h - 6;
      tree[i * 3 + 2] = r * Math.sin(theta);
      // Chaos
      chaos[i * 3] = (Math.random() - 0.5) * 30;
      chaos[i * 3 + 1] = (Math.random() - 0.5) * 30;
      chaos[i * 3 + 2] = (Math.random() - 0.5) * 30;
      // Gallery
      const gr = 10 + Math.random() * 5;
      const ga = Math.random() * Math.PI * 2;
      gallery[i * 3] = gr * Math.cos(ga);
      gallery[i * 3 + 1] =
        (Math.random() > 0.5 ? 6 : -6) + (Math.random() - 0.5) * 2;
      gallery[i * 3 + 2] = gr * Math.sin(ga);
      pos.set([tree[i * 3], tree[i * 3 + 1], tree[i * 3 + 2]], i * 3);
    }
    return [pos, tree, chaos, gallery];
  }, []);

  const points = useRef<THREE.Points>(null);
  useFrame((_state, delta) => {
    if (!points.current) return;
    const posAttr = points.current.geometry.attributes
      .position as THREE.BufferAttribute;
    const dampSpeed = 3 * delta;
    for (let i = 0; i < count; i++) {
      const ix = i * 3;
      let tx = treePos[ix],
        ty = treePos[ix + 1],
        tz = treePos[ix + 2];
      if (mode === 'CHAOS') {
        tx = chaosPos[ix];
        ty = chaosPos[ix + 1];
        tz = chaosPos[ix + 2];
      }
      if (mode === 'GALLERY') {
        tx = galleryPos[ix];
        ty = galleryPos[ix + 1];
        tz = galleryPos[ix + 2];
      }
      posAttr.array[ix] += (tx - posAttr.array[ix]) * dampSpeed;
      posAttr.array[ix + 1] += (ty - posAttr.array[ix + 1]) * dampSpeed;
      posAttr.array[ix + 2] += (tz - posAttr.array[ix + 2]) * dampSpeed;
    }
    posAttr.needsUpdate = true;
  });

  return (
    <points ref={points}>
      <bufferGeometry>
        <bufferAttribute
          attach="attributes-position"
          count={count}
          array={positions}
          itemSize={3}
        />
      </bufferGeometry>
      <pointsMaterial
        size={0.15}
        color="#aaffaa"
        transparent
        opacity={0.6}
        sizeAttenuation
        depthWrite={false}
        blending={THREE.AdditiveBlending}
        toneMapped={false}
      />
    </points>
  );
};

const CameraRig = () => {
  const { camera } = useThree();
  const handPos = useTreeStore((s) => s.handPosition);
  const mode = useTreeStore((s) => s.mode);

  useFrame((_state, delta) => {
    const factor = mode === 'GALLERY' ? 0.2 : 1;
    easing.damp3(
      camera.position,
      [handPos.x * 5 * factor, 2 + handPos.y * 2 * factor, 22],
      0.25,
      delta
    );
    camera.lookAt(0, 0, 0);
  });
  return null;
};

const Scene = () => {
  return (
    <>
      <CameraRig />
      <color attach="background" args={['#050505']} />
      <Environment preset="lobby" blur={1} />
      <ambientLight intensity={0.2} />
      <spotLight
        position={[10, 20, 10]}
        angle={0.3}
        penumbra={1}
        intensity={1}
        castShadow
        color="#fffae0"
      />

      <Snow />

      <group position={[0, 1, 0]}>
        <mesh position={[0, -5, 0]}>
          <cylinderGeometry args={[0.4, 0.8, 3, 8]} />
          <meshStandardMaterial color="#3d2817" />
        </mesh>

        <Foliage />
        <Ornaments count={120} />

        {USER_PHOTOS.map((url, i) => {
          const h = Math.random() * 8 - 2;
          const r = 5 * (1 - (h + 2) / 12) + 0.5;
          const angle = (i / USER_PHOTOS.length) * Math.PI * 2 * 3;
          const treePos = new THREE.Vector3(
            r * Math.cos(angle),
            h,
            r * Math.sin(angle)
          );
          const chaosPos = new THREE.Vector3(
            (Math.random() - 0.5) * 25,
            (Math.random() - 0.5) * 25,
            (Math.random() - 0.5) * 25
          );
          const baseGalleryAngle = (i / USER_PHOTOS.length) * Math.PI * 2;

          return (
            <Suspense key={i} fallback={null}>
              <Polaroid
                index={i}
                url={url}
                treePos={treePos}
                chaosPos={chaosPos}
                baseGalleryAngle={baseGalleryAngle}
              />
            </Suspense>
          );
        })}

        <mesh position={[0, 6.2, 0]}>
          <octahedronGeometry args={[0.8, 0]} />
          <meshStandardMaterial
            color="#ff0000"
            emissive="#ff0000"
            emissiveIntensity={3}
            toneMapped={false}
          />
        </mesh>
      </group>

      {/* 移除了不存在的 disableNormalPass 属性 */}
      <EffectComposer>
        <Bloom
          luminanceThreshold={0.5}
          mipmapBlur
          intensity={1.5}
          radius={0.6}
        />
        <Vignette eskil={false} offset={0.1} darkness={0.6} />
      </EffectComposer>
    </>
  );
};

export default function App() {
  const cycleMode = useTreeStore((s) => s.cycleMode);
  return (
    <div
      className="w-full h-screen bg-black relative overflow-hidden font-sans select-none cursor-pointer"
      onClick={cycleMode}
    >
      <div className="absolute top-8 left-8 z-10 pointer-events-none text-yellow-100/80">
        <h1 className="text-5xl font-bold tracking-tighter text-transparent bg-clip-text bg-gradient-to-r from-yellow-300 to-yellow-600 drop-shadow-[0_2px_10px_rgba(255,215,0,0.5)]">
          LUXURY XMAS
        </h1>
        <ul className="mt-4 space-y-1 text-sm font-mono">
          <li>
            <span className="text-white font-bold">✊ FIST</span> .... Tree
          </li>
          <li>
            <span className="text-white font-bold">☝️ INDEX</span> ... Gallery
            (Swipe & Zoom)
          </li>
          <li>
            <span className="text-white font-bold">🖐 PALM</span> .... Chaos
          </li>
        </ul>
      </div>
      <HandController />
      <Canvas
        shadows
        gl={{
          antialias: false,
          toneMapping: THREE.ReinhardToneMapping,
          toneMappingExposure: 0.8,
        }}
        camera={{ position: [0, 0, 24], fov: 45 }}
      >
        <Suspense
          fallback={
            <Html center className="text-yellow-500 font-mono">
              LOADING...
            </Html>
          }
        >
          <Scene />
        </Suspense>
      </Canvas>
    </div>
  );
}
