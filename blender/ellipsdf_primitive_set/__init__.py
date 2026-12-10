"""EllipSDF primitive sets in Blender.

Drag an ``.ellipsdf`` file (EllipSDF app: Export → Export for Blender) into the
3D viewport: it brings the character (armature, skinned mesh, one motion) with
the fitted primitives on it.  With your own matching character selected, only
the primitives go onto it.  A Unity scene recording (``.ellipsdfrec``, written by
EllipSDFSceneRecorder in the Unity project) dropped the same way brings the
animated bodies and simulation meshes (PC2 point caches in ``<take>_cache``
next to the file, Mesh Cache modifier) and the superquadrics keyed per frame.
Primitive-set JSON files import onto an existing
armature (File → Import).  Every primitive becomes
an object with a superquadric Geometry Nodes shape; the joint curves reshape
the primitives from the armature's pose on every frame, and multi-bone
primitives follow their bones like skinned vertices.  Results can be baked to
keyframes for rendering or export.

The file parsing and the math (``primitive_set_data``, ``primitive_runtime``)
do not need ``bpy``; everything Blender-specific is in ``blender_addon``.
"""

bl_info = {
    "name": "EllipSDF Primitive Sets",
    "author": "EllipSDF",
    "version": (1, 3, 1),
    "blender": (4, 2, 0),
    "location": "Drag an .ellipsdf / .ellipsdfrec file into the 3D viewport; File > Import > EllipSDF Figure / Primitive Set; View3D > Sidebar > EllipSDF",
    "description": "Import EllipSDF primitive sets (superquadrics + joint curves) and drive them "
                   "from the armature's animation",
    "category": "Import-Export",
}


def register():
    from . import blender_addon
    blender_addon.register()


def unregister():
    from . import blender_addon
    blender_addon.unregister()
