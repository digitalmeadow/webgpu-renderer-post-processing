import shader from "./TonemapPass.wgsl?raw";
import { PostPass, PostPassContext } from "@digitalmeadow/webgpu-renderer";

/**
 * `aces`: filmic contrast, hues shift as they brighten.
 * `neutral`: Khronos PBR Neutral. Colours pass through as they are; only highlights are compressed.
 * `agx`: Blender's default view. A long highlight roll-off, and colours pale as they brighten.
 */
export type TonemapCurve = "aces" | "neutral" | "agx";

export interface TonemapPassOptions {
  /** Scene exposure multiplier applied before tonemapping. Default: 1.0 */
  exposure?: number;
  /** Default: "aces" */
  curve?: TonemapCurve;
  /** AgX only: contrast about middle grey, as Blender's looks set it (1.2 is Medium High). Default: 1.0 */
  contrast?: number;
}

const CURVE_INDICES: Record<TonemapCurve, number> = {
  aces: 0,
  neutral: 1,
  agx: 2,
};

export class TonemapPass extends PostPass {
  private device: GPUDevice;

  private pipeline: GPURenderPipeline;
  private sampler: GPUSampler;
  private uniformsBuffer: GPUBuffer;
  private bindGroupLayout: GPUBindGroupLayout;

  private options: Required<TonemapPassOptions>;

  private bindGroup: GPUBindGroup | null = null;

  constructor(device: GPUDevice, options: TonemapPassOptions = {}) {
    super();
    this.device = device;

    this.options = {
      exposure: options.exposure ?? 1.0,
      curve: options.curve ?? "aces",
      contrast: options.contrast ?? 1.0,
    };

    const shaderModule = device.createShaderModule({
      label: "Tonemap Pass Shader",
      code: shader,
    });

    this.sampler = device.createSampler({
      magFilter: "linear",
      minFilter: "linear",
      addressModeU: "clamp-to-edge",
      addressModeV: "clamp-to-edge",
    });

    this.bindGroupLayout = device.createBindGroupLayout({
      label: "Tonemap Pass Bind Group Layout",
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.FRAGMENT,
          sampler: { type: "filtering" },
        },
        {
          binding: 1,
          visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: "float", viewDimension: "2d" },
        },
        {
          binding: 2,
          visibility: GPUShaderStage.FRAGMENT,
          buffer: { type: "uniform" },
        },
      ],
    });

    this.uniformsBuffer = device.createBuffer({
      label: "Tonemap Pass Uniforms",
      size: 16, // 4 x f32 (exposure, curve, contrast + padding)
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    const pipelineLayout = device.createPipelineLayout({
      bindGroupLayouts: [this.bindGroupLayout],
    });

    this.pipeline = device.createRenderPipeline({
      label: "Tonemap Pass Pipeline",
      layout: pipelineLayout,
      vertex: { module: shaderModule, entryPoint: "vs_main" },
      fragment: {
        module: shaderModule,
        entryPoint: "fs_main",
        targets: [{ format: "rgba16float" }],
      },
      primitive: { topology: "triangle-list" },
    });
  }

  get exposure(): number {
    return this.options.exposure;
  }

  set exposure(value: number) {
    this.options.exposure = value;
  }

  get curve(): TonemapCurve {
    return this.options.curve;
  }

  set curve(value: TonemapCurve) {
    this.options.curve = value;
  }

  get contrast(): number {
    return this.options.contrast;
  }

  set contrast(value: number) {
    this.options.contrast = value;
  }

  render(
    encoder: GPUCommandEncoder,
    input: GPUTextureView,
    output: GPUTextureView,
    _context: PostPassContext,
  ): void {
    this.device.queue.writeBuffer(
      this.uniformsBuffer,
      0,
      new Float32Array([
        this.options.exposure,
        CURVE_INDICES[this.options.curve],
        this.options.contrast,
        0,
      ]),
    );

    if (!this.bindGroup) {
      this.bindGroup = this.device.createBindGroup({
        label: "Tonemap Pass Bind Group",
        layout: this.bindGroupLayout,
        entries: [
          { binding: 0, resource: this.sampler },
          { binding: 1, resource: input },
          { binding: 2, resource: { buffer: this.uniformsBuffer } },
        ],
      });
    }

    const pass = encoder.beginRenderPass({
      label: "Tonemap Render Pass",
      colorAttachments: [
        {
          view: output,
          clearValue: { r: 0, g: 0, b: 0, a: 1 },
          loadOp: "clear",
          storeOp: "store",
        },
      ],
    });

    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.bindGroup!);
    pass.draw(3);
    pass.end();
  }

  resize(_width: number, _height: number): void {
    this.bindGroup = null;
  }
}
