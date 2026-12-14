#version 330 core

in vec2 v_uv;
out vec4 frag_color;

uniform sampler2D u_index_map;   // Size: (W/4, H/4) uint8 indices (R channel)
uniform sampler2D u_codebook;    // Size: (16, 256) RGBA raw color lookup (row = centroid, col = pixel)
uniform vec2 u_resolution;       // Original image resolution (W, H)
uniform float u_split_x;         // Split-screen wipe position [0.0 .. 1.0]
uniform sampler2D u_raw_ref;     // Optional raw reference texture for split-screen wipe

void main() {
    if (v_uv.x < u_split_x) {
        frag_color = texture(u_raw_ref, v_uv);
        return;
    }

    // 1. Compute absolute texel coordinates
    vec2 texel_coord = v_uv * u_resolution;

    // 2. Locate the 4x4 block index and in-block pixel offset
    vec2 block_coord = floor(texel_coord / 4.0);
    vec2 in_block = floor(mod(texel_coord, 4.0));

    // 3. Fetch centroid index directly from compressed index map (zero host inflation)
    int cluster_idx = int(round(texelFetch(u_index_map, ivec2(block_coord), 0).r * 255.0));

    // 4. Resolve pixel address within the 4x4 codebook block
    int pixel_index = int(in_block.y * 4.0 + in_block.x);

    // 5. Sample the codebook directly
    frag_color = texelFetch(u_codebook, ivec2(pixel_index, cluster_idx), 0);
}
