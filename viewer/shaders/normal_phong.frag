#version 330 core

in vec2 v_uv;
out vec4 frag_color;

uniform sampler2D u_albedo;        // Sprite RGBA albedo texture
uniform sampler2D u_normal_map;    // OpenGL tangent-space normal map RGB
uniform vec3 u_light_dir;          // Normalized light direction vector
uniform float u_split_x;
uniform sampler2D u_raw_ref;

void main() {
    if (v_uv.x < u_split_x) {
        frag_color = texture(u_raw_ref, v_uv);
        return;
    }

    vec4 albedo = texture(u_albedo, v_uv);
    vec3 normal = normalize(texture(u_normal_map, v_uv).rgb * 2.0 - 1.0);
    vec3 light_dir = normalize(u_light_dir);
    vec3 view_dir = vec3(0.0, 0.0, 1.0);
    vec3 half_vec = normalize(light_dir + view_dir);

    float ambient = 0.25;
    float diffuse = max(dot(normal, light_dir), 0.0) * 0.78;
    float specular = pow(max(dot(normal, half_vec), 0.0), 32.0) * 0.45;

    vec3 lit = albedo.rgb * (ambient + diffuse) + vec3(specular);
    frag_color = vec4(clamp(lit, 0.0, 1.0), albedo.a);
}
