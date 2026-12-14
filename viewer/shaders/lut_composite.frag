#version 330 core

in vec2 v_uv;
out vec4 frag_color;

uniform sampler2D u_base_index;    // 8-bit luminance index texture (R channel)
uniform sampler2D u_alpha_map;     // Alpha channel texture (R channel)
uniform sampler2D u_palette_lut;   // 256x1 RGBA palette LUT texture
uniform float u_split_x;
uniform sampler2D u_raw_ref;

void main() {
    if (v_uv.x < u_split_x) {
        frag_color = texture(u_raw_ref, v_uv);
        return;
    }

    float idx = texture(u_base_index, v_uv).r;
    float alpha = texture(u_alpha_map, v_uv).r;
    vec4 final_color = texture(u_palette_lut, vec2(idx, 0.5));
    frag_color = vec4(final_color.rgb, alpha);
}
