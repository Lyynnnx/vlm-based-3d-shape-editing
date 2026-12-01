import bpy, math, json
from mathutils import Vector
from pathlib import Path
root = Path('/Users/marinazaspa/PycharmProjects/vlm-based-3d-shape-editing')
obj_path = root / 'data_cache/obj_models/b5c9d06f19be4c92a1708515f6655573.obj'
out = root / 'output/presentation'
new_scene = bpy.data.scenes.new('Duck Turntable')
bpy.context.window.scene = new_scene
bpy.ops.wm.obj_import(filepath=str(obj_path))
meshes = [o for o in bpy.context.selected_objects if o.type == 'MESH']
for ob in meshes:
    ob.rotation_euler = (math.pi / 2, 0, 0)
    ob.data.materials.clear()
    mat = bpy.data.materials.new('Duck yellow')
    mat.diffuse_color = (0.93, 0.78, 0.12, 1)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get('Principled BSDF')
    bsdf.inputs['Base Color'].default_value = (0.93, 0.78, 0.12, 1)
    bsdf.inputs['Roughness'].default_value = 0.7
    ob.data.materials.append(mat)
    for poly in ob.data.polygons: poly.use_smooth = True
bpy.context.view_layer.update()
verts = [ob.matrix_world @ Vector(c) for ob in meshes for c in ob.bound_box]
mins = Vector([min(v[i] for v in verts) for i in range(3)])
maxs = Vector([max(v[i] for v in verts) for i in range(3)])
center = (mins+maxs)/2
size = max(maxs-mins)
(root/'.presentation-build/duck_bounds.json').write_text(json.dumps({'min':list(mins),'max':list(maxs),'size':size}))
cam_data = bpy.data.cameras.new('Orbit camera')
cam = bpy.data.objects.new('Orbit camera', cam_data)
bpy.context.collection.objects.link(cam)
bpy.context.scene.camera = cam
cam_data.type = 'ORTHO'
cam_data.ortho_scale = size*1.6
cam.location = center + Vector((size*2.5, -size*2.5, size*1.15))
cam.rotation_euler = (center-cam.location).to_track_quat('-Z','Y').to_euler()
for name, loc, power, scale in [('Key',(2,-3,5),900,4),('Fill',(-3,1,2),500,4)]:
    data=bpy.data.lights.new(name,'AREA'); data.energy=power; data.shape='DISK'; data.size=scale
    light=bpy.data.objects.new(name,data); bpy.context.collection.objects.link(light)
    light.location=center+Vector(loc); light.rotation_euler=(center-light.location).to_track_quat('-Z','Y').to_euler()
scene=bpy.context.scene
scene.render.engine='BLENDER_EEVEE'
scene.render.resolution_x=640; scene.render.resolution_y=640; scene.render.resolution_percentage=100
scene.render.image_settings.file_format='PNG'
scene.render.filepath=str(out/'duck_turntable_test.png')
scene.world.color=(0.18,0.18,0.18)
scene.render.film_transparent=False
bpy.ops.render.render(write_still=True)
