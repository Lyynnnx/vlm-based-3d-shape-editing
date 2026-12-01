import bpy, math
from mathutils import Vector
scene=bpy.context.scene
if not scene.name.startswith('Duck Color Turntable'): raise RuntimeError('Wrong scene')
meshes=[o for o in scene.objects if o.type=='MESH']
verts=[o.matrix_world @ Vector(c) for o in meshes for c in o.bound_box]
center=Vector([(max(v[i] for v in verts)+min(v[i] for v in verts))/2 for i in range(3)])
size=max(max(v[i] for v in verts)-min(v[i] for v in verts) for i in range(3))
cam=scene.camera
radius=size*3.1
for frame in range(1,102):
 angle=2*math.pi*(frame-1)/100+math.radians(-45)
 cam.location=center+Vector((radius*math.cos(angle),radius*math.sin(angle),size*0.72))
 cam.rotation_euler=(center-cam.location).to_track_quat('-Z','Y').to_euler()
 cam.keyframe_insert(data_path='location',frame=frame)
 cam.keyframe_insert(data_path='rotation_euler',frame=frame)
scene.frame_start=1;scene.frame_end=100;scene.render.fps=25
scene.camera.data.ortho_scale=size*1.4
scene.render.resolution_x=640;scene.render.resolution_y=640;scene.render.resolution_percentage=100
scene.render.image_settings.file_format='PNG'
scene.render.filepath='/Users/marinazaspa/PycharmProjects/vlm-based-3d-shape-editing/.presentation-build/duck_color_frames_smooth/frame_'
bpy.ops.render.render(animation=True)
