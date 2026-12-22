#!/usr/bin/env python3
"""Build reusable OpenUSD bottle assets and an independently positioned scene."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, Vt, PhysxSchema


NAMES = {'B1': 'COSTA bottle', 'B2': 'red drink can', 'B3': 'white blue-cap bottle', 'B4': 'clear cola bottle'}


def transform(prim, matrix):
    # OpenUSD matrices use row vectors; the measurement JSON uses column vectors.
    UsdGeom.Xformable(prim).AddTransformOp().Set(Gf.Matrix4d(*np.asarray(matrix).T.reshape(-1).tolist()))


def mesh(stage, path, profile, segments=96, dense=False, cap_bottom=True, cap_top=True):
    profile = np.array(profile, float)
    if dense:
        heights = np.unique(np.r_[profile[:, 0], np.linspace(profile[0, 0], profile[-1, 0], 250)])
        radii = np.interp(heights, profile[:, 0], profile[:, 1])
    else:
        heights, radii = profile.T
    angles = np.linspace(0, 2*np.pi, segments+1)
    vertices = np.zeros((len(heights), segments+1, 3), np.float32)
    vertices[:, :, 0] = radii[:, None]*np.cos(angles)
    vertices[:, :, 1] = radii[:, None]*np.sin(angles)
    vertices[:, :, 2] = heights[:, None]
    faces, counts = [], []
    for i in range(len(heights)-1):
        for j in range(segments):
            a = i*(segments+1)+j
            faces += [a, a+1, a+segments+2, a+segments+1]
            counts.append(4)
    if cap_bottom:
        faces += list(range(segments-1, -1, -1))
        counts.append(segments)
    top = (len(heights)-1)*(segments+1)
    if cap_top:
        faces += [top+j for j in range(segments)]
        counts.append(segments)
    result = UsdGeom.Mesh.Define(stage, path)
    result.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(vertices.reshape(-1, 3)))
    result.CreateFaceVertexCountsAttr(counts)
    result.CreateFaceVertexIndicesAttr(faces)
    result.CreateSubdivisionSchemeAttr('none')
    result.CreateExtentAttr([Gf.Vec3f(*vertices.reshape(-1, 3).min(0).tolist()),
                            Gf.Vec3f(*vertices.reshape(-1, 3).max(0).tolist())])
    result.CreateDoubleSidedAttr(False)
    uv = np.zeros((len(heights), segments+1, 2), np.float32)
    uv[:, :, 0] = np.linspace(0, 1, segments+1)
    uv[:, :, 1] = heights[:, None]/profile[-1, 0]
    UsdGeom.PrimvarsAPI(result).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray,
                                            UsdGeom.Tokens.vertex).Set(Vt.Vec2fArray.FromNumpy(uv.reshape(-1, 2)))
    return result


def material(stage, path, color=(.6, .6, .6), texture=None, opacity=1., roughness=.5):
    mat = UsdShade.Material.Define(stage, path)
    surface = UsdShade.Shader.Define(stage, path+'/Surface')
    surface.CreateIdAttr('UsdPreviewSurface')
    surface.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    surface.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(roughness)
    surface.CreateInput('opacity', Sdf.ValueTypeNames.Float).Set(opacity)
    surface.CreateInput('ior', Sdf.ValueTypeNames.Float).Set(1.5)
    mat.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), 'surface')
    if texture:
        uv = UsdShade.Shader.Define(stage, path+'/UV')
        uv.CreateIdAttr('UsdPrimvarReader_float2')
        uv.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('st')
        tex = UsdShade.Shader.Define(stage, path+'/Texture')
        tex.CreateIdAttr('UsdUVTexture')
        tex.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(texture))
        tex.CreateInput('sourceColorSpace', Sdf.ValueTypeNames.Token).Set('sRGB')
        tex.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(uv.ConnectableAPI(), 'result')
        tex.CreateInput('wrapS', Sdf.ValueTypeNames.Token).Set('repeat')
        tex.CreateInput('wrapT', Sdf.ValueTypeNames.Token).Set('clamp')
        surface.GetInput('diffuseColor').ConnectToSource(tex.ConnectableAPI(), 'rgb')
    return mat


def texture_from_view(model, fitted, mask, color, destination):
    profile = np.array(model['lathe_profile_z_radius_m'])
    H = profile[-1, 0]
    z = np.linspace(H, 0, 512)
    radius = np.interp(z, profile[:, 0], profile[:, 1])
    theta = np.linspace(0, 2*np.pi, 512)
    points = np.zeros((512, 512, 3))
    points[:, :, 0] = radius[:, None]*np.cos(theta)
    points[:, :, 1] = radius[:, None]*np.sin(theta)
    points[:, :, 2] = z[:, None]
    points += model['bottom_center_table_m']
    T = np.array(fitted['T_camera_table'])
    K = np.array(fitted['camera_matrix'])
    pc = points@T[:3, :3].T+T[:3, 3]
    u = np.rint(pc[:, :, 0]/pc[:, :, 2]*K[0, 0]+K[0, 2]).astype(int)
    v = np.rint(pc[:, :, 1]/pc[:, :, 2]*K[1, 1]+K[1, 2]).astype(int)
    camera_origin = np.linalg.inv(T)[:3, 3]
    slope = np.interp(z, (profile[:-1, 0]+profile[1:, 0])/2,
                      np.diff(profile[:, 1])/np.diff(profile[:, 0]))
    normals = np.zeros_like(points)
    normals[:, :, 0], normals[:, :, 1], normals[:, :, 2] = np.cos(theta), np.sin(theta), -slope[:, None]
    visible = np.sum(normals*(camera_origin-points), axis=2) > 0
    in_image = (u >= 0) & (u < color.shape[1]) & (v >= 0) & (v < color.shape[0])
    valid = in_image & visible
    uc, vc = np.clip(u, 0, color.shape[1]-1), np.clip(v, 0, color.shape[0]-1)
    valid &= mask[vc, uc]
    image = np.full((512, 512, 3), 150, np.uint8)
    image[valid] = color[vc[valid], uc[valid]]
    Image.fromarray(image).save(destination)
    Image.fromarray(valid.astype(np.uint8)*255).save(destination.with_name(destination.stem+'_observed.png'))
    return float(valid.mean())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--measurement-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output
    assets = out/'assets'
    assets.mkdir(parents=True, exist_ok=True)
    fitted = json.loads((args.measurement_dir/'fitted_profiles.json').read_text())
    measurements = json.loads((args.measurement_dir/'camera_measurements.json').read_text())
    masks = dict(np.load(args.measurement_dir/'object_masks.npz'))
    color = np.array(Image.open(Path(fitted['capture'])/'color.png').convert('RGB'))
    output = {'units': {'length': 'm', 'mass': 'kg'}, 'up_axis': 'Z',
              'coordinate_frame': 'table plane; origin shifted to fitted B1 bottom center; X camera-right, Y away, Z up',
              'objects': [], 'camera': {},
              'physics_status': 'NOT_IDENTIFIED: mass, contents, COM, inertia, friction, restitution, compliance unmeasured',
              'table_size_status': 'support patch is a construction aid; actual table edges/thickness unmeasured',
              'texture_status': 'front observation projected; unobserved back is gray; glass appearance is a placeholder'}
    anchor = np.array(fitted['models'][0]['bottom_center_table_m'])
    old_T = np.array(fitted['T_camera_table'])
    scene_T = old_T.copy()
    scene_T[:3, 3] += old_T[:3, :3]@anchor
    output['T_camera_table'] = scene_T.tolist()
    output['T_table_camera'] = np.linalg.inv(scene_T).tolist()
    for model, evidence in zip(fitted['models'], measurements['objects']):
        name = model['id']
        texture_file = assets/f'{name}_front_texture.png'
        observed_texture_fraction = texture_from_view(model, fitted, masks[name], color, texture_file)
        stage = Usd.Stage.CreateNew(str(assets/f'{name}.usda'))
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.)
        UsdPhysics.SetStageKilogramsPerUnit(stage, 1.)
        root = UsdGeom.Xform.Define(stage, '/Bottle')
        stage.SetDefaultPrim(root.GetPrim())
        root.GetPrim().SetCustomDataByKey('measurement:id', name)
        root.GetPrim().SetCustomDataByKey('measurement:assumption', model['shape_assumption'])
        root.GetPrim().SetCustomDataByKey('physics:status', output['physics_status'])
        root.GetPrim().SetCustomDataByKey('appearance:status', output['texture_status'])
        UsdGeom.Xform.Define(stage, '/Bottle/Looks')
        photo_mat = material(stage, '/Bottle/Looks/Front', texture=f'{name}_front_texture.png',
                             roughness=.32 if name == 'B2' else .5)
        glass_mat = material(stage, '/Bottle/Looks/GlassPlaceholder', color=(.88, .92, .95), opacity=.18, roughness=.08)
        visual = UsdGeom.Xform.Define(stage, '/Bottle/Visual')
        profile = np.array(model['lathe_profile_z_radius_m'])
        H = model['height_m']
        if name == 'B4':
            for i, (low, high, mat) in enumerate([(0., .50*H, glass_mat), (.50*H, .69*H, photo_mat),
                                                  (.69*H, .92*H, glass_mat), (.92*H, H, photo_mat)]):
                z = np.r_[low, profile[(profile[:, 0] > low) & (profile[:, 0] < high), 0], high]
                local_profile = np.c_[z, np.interp(z, profile[:, 0], profile[:, 1])]
                part = mesh(stage, f'/Bottle/Visual/Part{i}', local_profile, dense=True,
                            cap_bottom=i == 0, cap_top=i == 3)
                # Keep UV height in the complete-bottle coordinate range.
                st = UsdGeom.PrimvarsAPI(part).GetPrimvar('st')
                uv = np.array(st.Get())
                uv[:, 1] *= high/H
                st.Set(Vt.Vec2fArray.FromNumpy(uv.astype(np.float32)))
                UsdShade.MaterialBindingAPI.Apply(part.GetPrim()).Bind(mat)
        else:
            part = mesh(stage, '/Bottle/Visual/Body', profile, dense=True)
            UsdShade.MaterialBindingAPI.Apply(part.GetPrim()).Bind(photo_mat)
        colliders = UsdGeom.Xform.Define(stage, '/Bottle/Colliders')
        for i in range(len(profile)-1):
            collider = mesh(stage, f'/Bottle/Colliders/Frustum{i:02d}', profile[i:i+2], segments=32)
            collider.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
            UsdPhysics.CollisionAPI.Apply(collider.GetPrim())
            UsdPhysics.MeshCollisionAPI.Apply(collider.GetPrim()).CreateApproximationAttr('convexHull')
            contact = PhysxSchema.PhysxCollisionAPI.Apply(collider.GetPrim())
            contact.CreateContactOffsetAttr(.001)
            contact.CreateRestOffsetAttr(0.)
        stage.GetRootLayer().Save()
        item = {**model, 'name': NAMES[name], 'asset': f'assets/{name}.usda',
                'bottom_center_table_m': (np.array(model['bottom_center_table_m'])-anchor).tolist(),
                'opaque_body_depth_diameter_m': evidence['body_diameter_depth_fit_m'] if name != 'B4' else None,
                'depth_fit_status': 'opaque body band fitted' if name != 'B4' else 'rejected: transparent returns do not form a single reliable visible circular arc',
                'depth_inlier_rms_mm': evidence['circle_rms_inlier_mm'],
                'stable_depth_fraction': evidence['stable_depth_fraction_in_mask'],
                'front_texture_observed_fraction': observed_texture_fraction,
                'mass_kg': None, 'center_of_mass_m': None, 'inertia_kg_m2': None,
                'friction_static': None, 'friction_dynamic': None, 'restitution': None,
                'height_budget_mm_unvalidated': 3. if model['height_source'].startswith('user_ruler') else (4. if name == 'B1' else 5.),
                'diameter_budget_mm_unvalidated': 5. if name == 'B4' else 4.,
                'yaw_rad': None,
                'yaw_status': 'axisymmetric shape; label yaw baked only for current viewpoint; full label unwrap unavailable'}
        output['objects'].append(item)

    scene = Usd.Stage.CreateNew(str(out/'scene_geometry.usda'))
    UsdGeom.SetStageUpAxis(scene, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(scene, 1.)
    UsdPhysics.SetStageKilogramsPerUnit(scene, 1.)
    world = UsdGeom.Xform.Define(scene, '/World')
    scene.SetDefaultPrim(world.GetPrim())
    world.GetPrim().SetCustomDataByKey('measurement:status', 'Geometry estimate; see scene_parameters.json for limitations')
    for item in output['objects']:
        prim = scene.DefinePrim(f'/World/{item["id"]}', 'Xform')
        prim.GetReferences().AddReference(item['asset'])
        UsdGeom.Xformable(prim).AddTranslateOp().Set(Gf.Vec3d(*item['bottom_center_table_m']))
    table = UsdGeom.Cube.Define(scene, '/World/TableSupportPatch')
    table.CreateSizeAttr(1.)
    UsdGeom.Xformable(table).AddTranslateOp().Set(Gf.Vec3d(.15, .05, -.0125))
    UsdGeom.Xformable(table).AddScaleOp().Set(Gf.Vec3d(.85, .8, .025))
    table.CreateDisplayColorAttr([(.55, .42, .29)])
    table.GetPrim().SetCustomDataByKey('measurement:status', 'Only top plane measured; patch dimensions and thickness are placeholders')
    UsdPhysics.CollisionAPI.Apply(table.GetPrim())
    PhysxSchema.PhysxCollisionAPI.Apply(table.GetPrim()).CreateContactOffsetAttr(.001)
    PhysxSchema.PhysxCollisionAPI.Apply(table.GetPrim()).CreateRestOffsetAttr(0.)
    dome = UsdLux.DomeLight.Define(scene, '/World/Light')
    dome.CreateIntensityAttr(550.)
    phys = UsdPhysics.Scene.Define(scene, '/World/PhysicsScene')
    phys.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    phys.CreateGravityMagnitudeAttr(9.81)
    PhysxSchema.PhysxSceneAPI.Apply(phys.GetPrim()).CreateTimeStepsPerSecondAttr(120)
    cam = UsdGeom.Camera.Define(scene, '/World/MeasuredCamera')
    camera_pose = np.linalg.inv(scene_T)
    # Local USD camera is x right, y up, -z forward.
    camera_pose[:3, :3] = camera_pose[:3, :3]@np.diag([1., -1., -1.])
    transform(cam.GetPrim(), camera_pose)
    K = np.array(fitted['camera_matrix'])
    focal = 10.
    cam.CreateFocalLengthAttr(focal)
    cam.CreateHorizontalApertureAttr(focal*848/K[0, 0])
    cam.CreateVerticalApertureAttr(focal*530/K[1, 1])
    cam.CreateHorizontalApertureOffsetAttr(focal*(848/2-K[0, 2])/K[0, 0])
    cam.CreateVerticalApertureOffsetAttr(focal*(K[1, 2]-530/2)/K[1, 1])
    cam.CreateClippingRangeAttr(Gf.Vec2f(.03, 20.))
    cam.CreateFocusDistanceAttr(.4)
    cam.CreateFStopAttr(0.)
    cam.GetPrim().SetCustomDataByKey('measurement:resolution', Vt.IntArray([848, 530]))
    output['camera'] = {'K': K.tolist(), 'resolution': [848, 530], 'distortion': [0.]*8,
                        'image_type': 'rectified RGB and aligned depth', 'fov_horizontal_deg': float(np.degrees(2*np.arctan(848/(2*K[0, 0])))),
                        'fov_vertical_deg': float(np.degrees(2*np.arctan(530/(2*K[1, 1]))))}
    scene.GetRootLayer().Save()

    # A separate file makes assumed dynamics explicit, and keeps geometry reusable.
    dyn = Usd.Stage.CreateNew(str(out/'scene_dynamic_PLACEHOLDERS.usda'))
    dyn.GetRootLayer().subLayerPaths.append('scene_geometry.usda')
    UsdGeom.SetStageMetersPerUnit(dyn, 1.)
    UsdGeom.SetStageUpAxis(dyn, UsdGeom.Tokens.z)
    UsdPhysics.SetStageKilogramsPerUnit(dyn, 1.)
    mat = UsdShade.Material.Define(dyn, '/World/PlaceholderContactMaterial')
    pm = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    pm.CreateStaticFrictionAttr(.5)
    pm.CreateDynamicFrictionAttr(.4)
    pm.CreateRestitutionAttr(0.)
    for item in output['objects']:
        prim = dyn.GetPrimAtPath('/World/'+item['id'])
        UsdPhysics.RigidBodyAPI.Apply(prim)
        UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(.1)
        body = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
        body.CreateSolverPositionIterationCountAttr(16)
        body.CreateSolverVelocityIterationCountAttr(4)
        prim.SetCustomDataByKey('physics:status', 'TEST PLACEHOLDERS: mass=0.1 kg, friction=0.5/0.4, restitution=0; none are measured')
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, materialPurpose='physics')
    UsdShade.MaterialBindingAPI.Apply(dyn.GetPrimAtPath('/World/TableSupportPatch')).Bind(mat, materialPurpose='physics')
    dyn.GetRootLayer().Save()
    output['physics_preview_placeholders'] = {'mass_kg_each': .1, 'friction_static': .5, 'friction_dynamic': .4,
                                             'restitution': 0., 'status': 'test values only; replace or randomize before sim2real training'}
    (out/'scene_parameters.json').write_text(json.dumps(output, ensure_ascii=False, indent=2))
    print('EXPORTED', str(out.resolve()))
    for item in output['objects']:
        print(item['id'], round(item['height_m']*1000, 1), round(item['max_diameter_m']*1000, 1), item['bottom_center_table_m'])


if __name__ == '__main__':
    main()
