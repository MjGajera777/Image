#version 330 core

in vec2 v_uv;
out vec4 frag_color;

uniform sampler2D u_sdf_grid;      // Downsampled SDF encoded in [0..1] (0.5 == zero crossing)
uniform sampler2D u_rgb_grid;      // Downsampled low-res RGB color field
uniform float u_edge_softness;     // Smoothstep half-width (e.g. 0.04)
uniform float u_split_x;
uniform sampler2D u_raw_ref;

void main() {
    if (v_uv.x < u_split_x) {
        frag_color = texture(u_raw_ref, v_uv);
        return;
    }

    float sdf = texture(u_sdf_grid, v_uv).r * 2.0 - 1.0;
    float alpha = smoothstep(-u_edge_softness, u_edge_softness, sdf);
    vec3 color = texture(u_rgb_grid, v_uv).rgb;
    frag_color = vec4(color * step(0.001, alpha), alpha);
}
