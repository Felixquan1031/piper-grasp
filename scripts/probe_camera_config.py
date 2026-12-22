"""Read-only camera configuration probe; never imports robot control."""
import json
import pyorbbecsdk as ob

ctx=ob.Context();devices=ctx.query_devices();device=devices.get_device_by_index(0)
print('camera',device.get_device_info().get_name(),flush=True)
for name in ('get_current_depth_work_mode','get_depth_work_mode_list'):
    if hasattr(device,name):
        try:
            value=getattr(device,name)()
            print(name,str(value),flush=True)
            if hasattr(value,'name'):print('mode_name',value.name,flush=True)
            if hasattr(value,'get_count'):
                print('mode_count',value.get_count(),flush=True)
                for i in range(value.get_count()):print('mode',str(value.get_depth_work_mode_by_index(i)),flush=True)
        except Exception as e:print('query_error',str(e),flush=True)
sensor=device.get_sensor(ob.OBSensorType.DEPTH_SENSOR)
for f in sensor.get_recommended_filters():
    print('filter',f.get_name(),f.is_enabled(),flush=True)
    for s in f.get_config_schema_vec():
        print('config',s.name,s.min,s.max,s.default,f.get_config_value(s.name),flush=True)
