#version 330 core

in vec2 v_uv;
out vec4 frag_color;

uniform sampler2D u_anchor;      // Size: (W/B, H/B) RGBA anchor layer
uniform sampler2D u_delta;       // Size: (W, H) offset-binary quantized delta residuals
uniform vec2 u_resolution;       // Original image resolution (W, H)
uniform float u_block_size;      // Block size (2.0 or 4.0)
uniform float u_delta_scale;     // Reconstruction step scale
uniform float u_split_x;
uniform sampler2D u_raw_ref;

void main() {
    if (v_uv.x < u_split_x) {
        frag_color = texture(u_raw_ref, v_uv);
        return;
    }

    vec2 texel_coord = v_uv * u_resolution;
    ivec2 anchor_coord = ivec2(floor(texel_coord / u_block_size));
    ivec2 px_coord = ivec2(floor(texel_coord));

    vec4 base_col = texelFetch(u_anchor, anchor_coord, 0);
    vec4 delta_enc = texelFetch(u_delta, px_coord, 0);
    // Offset-binary MUX decode: map [0..1] back to signed [-0.5..+0.5] scaled delta
    vec4 signed_delta = (delta_enc - 0.5) * u_delta_scale;

    frag_color = clamp(base_col + signed_delta, 0.0, 1.0);
}
