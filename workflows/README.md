# ComfyUI workflows for Qwen-Image (you must provide these)

We do not ship a workflow because ComfyUI node names change between versions and we could not verify one.

1. Run ComfyUI and open its built-in **Qwen-Image** template (Workflow -> Browse Templates). Make sure it generates an image on your machine.
2. Enable dev options, then **Save (API Format)** -> `workflows/qwen_image_t2i_api.json`.
3. Open that JSON and replace the values you want the app to control with these placeholders (keep the quotes):
   - prompt text   -> `"{{prompt}}"`
   - seed          -> `"{{seed}}"`
   - width/height  -> `"{{width}}"`, `"{{height}}"`
   - steps         -> `"{{steps}}"`
   Placeholders that are the whole string become real numbers automatically.
4. For image editing, do the same with the **Qwen-Image-Edit** template into `workflows/qwen_image_edit_api.json`, and use `"{{image}}"` for the LoadImage node's `image` input.
