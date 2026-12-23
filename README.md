# Darts Blender Add-on

This add-on provides support for exporting a Blender scene as a Darts `.json` scene file with meshes saved as OBJ files in a `meshes/<scene name>` subdirectory and textures in a `textures` subdirectory. The plugin is primarily useful for converting blender objects and positioning the camera, though it does provide rudimentary support for converting some Blender materials to Darts materials.

## Features:
* Camera:
  * Exports the camera position, resolution, field-of-view, and depth-of-field settings (only perspective cameras are supported)
* Background:
  * The node graph of the world's Surface is converted to a darts `"background"` with a texture, for example a constant color or an (optionally rotated) environment map `"envmap"`. The strength of the Background node scales the texture.
  * When the option to convert the background is off, or the world doesn't use nodes, the background is the world's viewport color. A scene without a world doesn't get a `"background"`, so darts renders a black background, as Cycles does.
* Integrator:
  * Optionally sets an `"integrator"` depending on export settings: `"normals"`, `"ambient occlusion"`, `"path tracer mats"`, `"path tracer nee"`, `"path tracer mis"` (the default), `"volume path tracer mis"` or `"photon mapper"`
  * For every integrator except `"normals"` and `"ambient occlusion"`, writes the Cycles "Filter Glossy" value as `"filter glossy"`
* Sampler:
  * Optionally sets an `"sampler"` depending on export settings. Sets the number of samples according to the Cycles Render "Max samples" field
* Materials:
  * Can either export a single default `"diffuse"` material for all surfaces, a placeholder `"diffuse"` material for each Blender surface, or it can convert each Blender material into a corresponding Darts material as follows:
    * Diffuse BSDF -> `"diffuse"` ("Roughness" parameter is ignored)
    * Emission -> `"emission"`
    * Glass BSDF -> `"dielectric"` or `"rough dielectric"` depending whether distribution is set to "Sharp"
    * Glossy BSDF and Anisotropic BSDF -> `"(rough) conductor"`, `"blinn-phong"`, `"phong"`, or `"metal"` depending on export settings
    * Principled BSDF -> `"principled"` (darts' Disney BSDF). The exporter warns about inputs that the Disney BSDF doesn't have, wraps the material in an `"add"` with an `"emission"` if the emission strength isn't zero, and in a `"mix"` with a `"transparent"` material if the alpha is below 1.
    * Transparent BSDF -> `"transparent"`
    * Mix Shader -> `"mix"`, supports scalar blend factors as well as Fresnel blends
    * Add Shader -> `"add"`
  * Additionally, for all of the above materials, if a normal map or bump map is specified in the shader, the exporter writes it as a darts `"normal map"` or `"bump map"` in the `"normal"` input of the material
  * Textures are supported for many of the parameters of the above shaders. The exporter converts image, environment, checker, brick, gradient, noise, voronoi, wave and white noise textures, and the Mapping, Texture Coordinate, UV Map, Color Attribute, Math, Mix, Clamp, Color Ramp, Separate Color, Separate XYZ, Fresnel, Layer Weight, Blackbody, Wavelength, Wireframe and Light Path nodes. Noise textures use the fBM type, and Musgrave textures aren't supported.
  * If nothing is linked to the Vector input of a procedural texture, the exporter writes the generated coordinates that Cycles uses. If "Coord texture" is turned off, as in the Assignment 3 preset, Darts looks up these textures in world space, and the exporter warns about the ones that look different in Cycles.
  * Image files are copied to a `textures/` subdirectory. A packed or generated image is written as a new file, and an image in a color space other than sRGB or linear is converted to a linear OpenEXR file.
* Volumes:
  * Volume Scatter, Volume Absorption and Principled Volume shaders become a `"homogeneous"` medium with the same coefficients as in Cycles
  * Volume objects become a cube with a `"nanovdb"` medium. The exporter converts the density grid of the OpenVDB file into a NanoVDB file (`.nvdb`) in a `volumes/` subdirectory. Only float grids of fog volumes are supported.
* Surfaces:
  * All meshes, fonts, metaballs, and NURBS surfaces are exported as OBJ meshes into a `meshes/<scene name>/` subdirectory, so scenes in the same directory don't overwrite each other's meshes
  * Options to write out UVs, normals, and apply modifiers (like subdivision surfaces)
  * Objects can be exported as a single OBJ file for the whole scene, or split into separate OBJ files per Blender object (the default). Darts supports multiple materials for different faces of a single mesh (for each OBJ material, Darts looks for a Darts material with the same name, otherwise it uses the material set for the entire mesh).
  * Can disable mesh and/or texture output. If nothing about the geometry changes (e.g. only camera or material parameters), this can considerably speed up export.
* Lights:
  * All Blender lights are converted to corresponding Darts lights, with the same power as in Cycles:
    * Point -> `"point light"`, with the light's radius and its Soft Falloff option (a disk that faces the receiver, or a sphere if the option is off)
    * Sun -> `"sun light"`
    * Spot -> `"spot light"`, with the radius and Soft Falloff option as for point lights
    * Area -> `"quad"` or `"disk"` (depending on the light shape) with an emissive `"emission"` material (note that in Darts these are real surfaces, which the camera sees and which cast shadows, while Cycles hides lights from the camera and lets other light pass through them)

## Installation

- Create a `.zip` file of this directory (In GitHub use **Code** -> **Download ZIP**)
- Drag the zip file onto Blender to install it.
- After the plugin is installed, it has to be activated by clicking the checkbox next to it in the Add-ons menu.

### Requirements

* `Blender >= 4.2`
