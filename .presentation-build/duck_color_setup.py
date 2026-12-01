import bpy, math, json
from mathutils import Vector
from pathlib import Path
root=Path('/Users/marinazaspa/PycharmProjects/vlm-based-3d-shape-editing')
glb=Path('/Users/marinazaspa/.objaverse/hf-objaverse-v1/glbs/000-042/b5c9d06f19be4c92a1708515f6655573.glb')
scene=bpy.data.scenes.new('Duck Color Turntable')
bpy.context.window.scene=scene
bpy.ops.import_scene.gltf(filepath=str(glb))
meshes=[o for o in scene.objects if o.type=='MESH']
if not meshes: raise RuntimeError('No meshes imported from GLB')
verts=[ob.matrix_world @ Vector(c) for ob in meshes for c in ob.bound_box]
mins=Vector([min(v[i] for v in verts) for i in range(3)])
maxs=Vector([max(v[i] for v in verts) for i in range(3)])
center=(mins+maxs)/2
size=max(maxs-mins)
(root/'.presentation-build/duck_color_bounds.json').write_text(json.dumps({'min':list(mins),'max':list(maxs),'size':size,'objects':[(o.name,[m.name for m in o.data.materials]) for o in meshes]}))
cam_data=bpy.data.cameras.new('Orbit camera')
cam=bpy.data.objects.new('Orbit camera',cam_data); scene.collection.objects.link(cam); scene.camera=cam
cam_data.type='ORTHO'; cam_data.ortho_scale=size*1.7
cam.location=center+Vector((size*2.5,-size*2.5,size*1.0))
cam.rotation_euler=(center-cam.location).to_track_quat('-Z','Y').to_euler()
for name,loc,power,scale in [('Key',(2,-3,5),900,4),('Fill',(-3,1,2),500,4)]:
 data=bpy.data.lights.new(name,'AREA');data.energy=power;data.shape='DISK';data.size=scale
 light=bpy.data.objects.new(name,data);scene.collection.objects.link(light)
 light.location=center+Vector(loc)*size;light.rotation_euler=(center-light.location).to_track_quat('-Z','Y').to_euler()
scene.world=bpy.data.worlds.new('Duck Color World');scene.world.color=(0.8,0.8,0.8)
scene.render.engine='BLENDER_EEVEE'
scene.render.resolution_x=640;scene.render.resolution_y=640;scene.render.resolution_percentage=100
scene.render.image_settings.file_format='PNG'
scene.render.filepath=str(root/'output/presentation/duck_color_test.png')
bpy.ops.render.render(write_still=True)
