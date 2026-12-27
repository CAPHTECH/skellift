/**
 * @skellift/webgpu — MIT-licensed TypeScript definitions for the SkelLift SDK wrapper.
 * Engine binaries (.wasm/WGSL) and model weights (.kfw/.kdet/.k3d) are licensed separately.
 */

export type FilterPreset = 'snappy' | 'balanced' | 'smooth' | 'off';

export type VideoInputMode = 'auto' | 'zero-copy' | 'canvas-rgba';

export interface FilterConfig {
  enabled: boolean;
  minCutoff: number;
  beta: number;
}

export interface Keypoint2D {
  /** Normalized image X coordinate (may fall slightly outside [0, 1] near frame edges). */
  x: number;
  /** Normalized image Y coordinate (may fall slightly outside [0, 1] near frame edges). */
  y: number;
  /** Confidence score in [0, 1]. */
  score: number;
}

export interface Keypoint3D {
  /** Relative 3D X coordinate in meters (+X image right, origin = shoulder midpoint). */
  x: number;
  /** Relative 3D Y coordinate in meters (+Y up). */
  y: number;
  /** Relative 3D Z coordinate in meters (+Z toward camera). */
  z: number;
}

export interface PoseFrameResult {
  /** 17 COCO keypoints in normalized [0, 1] video coordinates. */
  keypoints2d: Keypoint2D[];
  /** Optional 17 3D keypoints in meters (present when lifter3dModelUrl is loaded). */
  keypoints3d: Keypoint3D[] | null;
  /** Active normalized RoI [x0, y0, width, height]. */
  roi: [number, number, number, number];
  /** Measured end-to-end JS+GPU time in milliseconds. */
  e2eMs: number;
  /** Latest GPU compute timestamp duration in milliseconds (0 when unavailable). */
  gpuMs: number;
  /** Active video ingestion path for this frame. */
  inputMode: 'zero-copy' | 'canvas-rgba';
}

export interface SkelLiftOptions {
  /** URL of the generated WASM JS glue module (skellift_webgpu.js). */
  wasmModuleUrl: string;
  /** URL or raw bytes for the 2D pose model (.kfw). */
  poseModelUrl: string | Uint8Array;
  /** Optional URL or raw bytes for the person detector model (.kdet). */
  detectorModelUrl?: string | Uint8Array;
  /** Optional URL or raw bytes for the 2D->3D lifter model (.k3d). */
  lifter3dModelUrl?: string | Uint8Array;
  /** Enable temporal diff-gate. Auto-detected from "*_static.kfw" URL suffix only (pass false explicitly when supplying Uint8Array bytes for static models). */
  temporalEnabled?: boolean;
  /** One-Euro smoothing preset or custom parameters. Defaults to 'snappy'. */
  filter?: FilterPreset | FilterConfig;
  /** Enable self-guided RoI tracking between frames. Defaults to true. */
  roiTracking?: boolean;
  /** Video ingestion path. 'auto' uses 'canvas-rgba' on Safari/WebKit and 'zero-copy' elsewhere. */
  videoMode?: VideoInputMode;
  /** Confidence threshold below which the detector re-acquires the RoI. Defaults to 0.30. */
  reacquireScoreThreshold?: number;
}

export interface SkelLiftPipeline {
  readonly modelVersion: number;
  readonly inputWidth: number;
  readonly inputHeight: number;
  readonly hasShaderF16: boolean;
  readonly hasTimestampQuery: boolean;
  readonly hasDetector: boolean;
  readonly hasLifter3D: boolean;
  readonly resolvedVideoMode: 'zero-copy' | 'canvas-rgba';
  /** Run 2D (and optional 3D) inference on the current frame of an HTMLVideoElement. */
  estimate(video: HTMLVideoElement, timestampMs?: number): Promise<PoseFrameResult>;
  /** Update the 2D One-Euro filter preset or parameters at runtime. */
  setFilter(filter: FilterPreset | FilterConfig): void;
  /** Reset RoI tracking, temporal state, and smoothing filters. */
  reset(): void;
  /** Release WASM/GPU engine instances. */
  dispose(): void;
}

export declare function createSkelLift(options: SkelLiftOptions): Promise<SkelLiftPipeline>;

export declare const COCO_KEYPOINT_NAMES: readonly string[];
export declare const COCO_SKELETON_EDGES: readonly (readonly [number, number])[];
