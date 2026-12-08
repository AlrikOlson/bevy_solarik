mod atomic_pod;
mod batched_uniform_buffer;
mod bind_group;
mod bind_group_entries;
mod bind_group_layout;
mod bindless;
mod buffer;
mod buffer_vec;
mod gpu_array_buffer;
mod pipeline;
mod pipeline_cache;
mod pipeline_compile;
mod pipeline_specializer;
mod sparse_buffer_vec;
mod specializer;
mod storage_buffer;
mod storage_upload;
mod texture;
mod uniform_buffer;

pub use atomic_pod::*;
pub use bind_group::*;
pub use bind_group_entries::*;
pub use bind_group_layout::*;
pub use bindless::*;
pub use buffer::*;
pub use buffer_vec::*;
pub use gpu_array_buffer::*;
pub use pipeline::*;
pub use pipeline_cache::*;
pub use pipeline_compile::{PipelineCompileProgress, PipelineCompileStage};
pub use pipeline_specializer::*;
pub use sparse_buffer_vec::*;
pub use specializer::*;
pub use storage_buffer::*;
pub use storage_upload::*;
pub use texture::*;
pub use uniform_buffer::*;

// TODO: decide where re-exports should go
pub use wgpu::{
    AccelerationStructureFlags, AccelerationStructureGeometryFlags,
    AccelerationStructureUpdateMode, AdapterInfo as WgpuAdapterInfo, AddressMode, AstcBlock,
    AstcChannel, BindGroupDescriptor, BindGroupEntry, BindGroupLayoutEntry, BindingResource,
    BindingType, Blas, BlasBuildEntry, BlasGeometries, BlasGeometrySizeDescriptors,
    BlasTriangleGeometry, BlasTriangleGeometrySizeDescriptor, BlendComponent, BlendFactor,
    BlendOperation, BlendState, BufferAddress, BufferAsyncError, BufferBinding, BufferBindingType,
    BufferDescriptor, BufferSize, BufferUsages, COPY_BUFFER_ALIGNMENT, ColorTargetState,
    ColorWrites, CommandEncoder, CommandEncoderDescriptor, CompareFunction, ComputePass,
    ComputePassDescriptor, ComputePipelineDescriptor as RawComputePipelineDescriptor,
    CreateBlasDescriptor, CreateTlasDescriptor, DepthBiasState, DepthStencilState, DownlevelFlags,
    Extent3d, Face, Features as WgpuFeatures, FilterMode, FragmentState as RawFragmentState,
    FrontFace, ImageSubresourceRange, IndexFormat, Limits as WgpuLimits, LoadOp, MapMode,
    MeshPipelineDescriptor as RawMeshPipelineDescriptor, MeshState as RawMeshState,
    MipmapFilterMode, MultisampleState, Operations, Origin3d, PipelineCompilationOptions,
    PipelineLayout, PipelineLayoutDescriptor, PollType, PolygonMode, PrimitiveState,
    PrimitiveTopology, QuerySet, RenderPassColorAttachment, RenderPassDepthStencilAttachment,
    RenderPassDescriptor, RenderPassTimestampWrites,
    RenderPipelineDescriptor as RawRenderPipelineDescriptor, Sampler as WgpuSampler,
    SamplerBindingType, SamplerDescriptor, ShaderModule, ShaderModuleDescriptor, ShaderSource,
    ShaderStages, StencilFaceState, StencilOperation, StencilState, StorageTextureAccess, StoreOp,
    TaskState as RawTaskState, TexelCopyBufferInfo, TexelCopyBufferLayout, TexelCopyTextureInfo,
    TextureAspect, TextureChannel, TextureDescriptor, TextureDimension, TextureFormat,
    TextureFormatFeatureFlags, TextureFormatFeatures, TextureSampleType, TextureUsages,
    TextureView as WgpuTextureView, TextureViewDescriptor, TextureViewDimension, Tlas,
    TlasInstance, VertexAttribute, VertexBufferLayout as RawVertexBufferLayout, VertexFormat,
    VertexState as RawVertexState, VertexStepMode,
    util::{
        BufferInitDescriptor, DispatchIndirectArgs, DrawIndexedIndirectArgs, DrawIndirectArgs,
        TextureDataOrder,
    },
};

pub mod encase {
    pub use bevy_encase_derive::ShaderType;
    pub use encase::*;
}

pub use self::encase::{ShaderSize, ShaderType};

pub use bevy_material::{
    bind_group_layout_entries::{
        BindGroupLayoutEntries, BindGroupLayoutEntryBuilder, DynamicBindGroupLayoutEntries,
        IntoBindGroupLayoutEntryBuilder, IntoBindGroupLayoutEntryBuilderArray,
        IntoIndexedBindGroupLayoutEntryBuilderArray, binding_types,
    },
    descriptor::{
        BindGroupLayoutDescriptor, CachedComputePipelineId, CachedRenderPipelineId,
        ComputePipelineDescriptor, FragmentState, PipelineDescriptor, RenderPipelineDescriptor,
        VertexState,
    },
    specialize::SpecializedMeshPipelineError,
};
