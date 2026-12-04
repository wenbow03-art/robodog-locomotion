"""Exercise actual ROS adapter callbacks with fake transport, not a live ROS/hardware test."""
import copy
import json
import sys
import tempfile
import types
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import ros2_node as app
from runtime import Policy


def run(publish=False, stale=False, competing=False):
    sim = dict(now=1., nodes=[], packets={})
    def message():
        return types.SimpleNamespace(header=types.SimpleNamespace(stamp=None))
    def stamp():
        nanoseconds = round((1000.+sim['now'])*1e9)
        return types.SimpleNamespace(sec=nanoseconds//10**9,nanosec=nanoseconds%10**9)
    class Publisher:
        def __init__(self, topic):self.topic=topic
        def publish(self,msg):sim['packets'].setdefault(self.topic,[]).append(copy.deepcopy(msg))
    class Node:
        def __init__(self,*args):self.callbacks={};sim['nodes'].append(self)
        def resolve_topic_name(self,name):return name
        def get_parameter(self,name):return types.SimpleNamespace(value=False)
        def count_publishers(self,topic):
            if topic=='/flat2400/imu':return 1
            return 1 if competing else (1 if getattr(self,'motor',None) else 0)
        def create_publisher(self,kind,topic,qos):return Publisher(topic)
        def create_subscription(self,kind,topic,callback,qos):self.callbacks[topic]=callback;return callback
        def create_timer(self,period,callback):self.timer_callback=callback;return callback
        def get_logger(self):return types.SimpleNamespace(info=lambda x:None,error=lambda x:None)
        def get_clock(self):
            return types.SimpleNamespace(now=lambda:types.SimpleNamespace(nanoseconds=round((1000+sim['now'])*1e9),to_msg=stamp))
        def destroy_node(self):pass
    contract=json.loads((ROOT/'config/calibration.template.json').read_text())
    names=[x['sdk'] for x in contract['joint_mapping']]
    def spin_once(node,timeout_sec):
        sim['now']+=.02
        if not stale or sim['now']<1.2:
            joint=message();joint.header.stamp=stamp();joint.name=list(reversed(names))
            joint.position=joint.velocity=[0.]*12
            node.callbacks['/joint_actuator_states'](joint)
            imu=message();imu.header.stamp=stamp()
            imu.orientation=types.SimpleNamespace(x=0.,y=0.,z=0.,w=1.)
            imu.angular_velocity=types.SimpleNamespace(x=0.,y=0.,z=0.)
            imu.orientation_covariance=imu.angular_velocity_covariance=[0.]*9
            node.callbacks['/flat2400/imu'](imu)
        command=types.SimpleNamespace(linear=types.SimpleNamespace(x=.5,y=0.,z=0.),angular=types.SimpleNamespace(x=0.,y=0.,z=0.))
        node.callbacks['/flat2400/cmd_vel'](command)
        node.timer_callback()
    modules={}
    for key in ['rclpy','rclpy.node','rclpy.qos','sensor_msgs','sensor_msgs.msg','geometry_msgs','geometry_msgs.msg','std_msgs','std_msgs.msg','robot_common_interface','robot_common_interface.msg']:
        modules[key]=types.ModuleType(key)
    modules['rclpy'].init=lambda **kw:None
    modules['rclpy'].shutdown=lambda:None
    modules['rclpy'].ok=lambda:True
    modules['rclpy'].spin_once=spin_once
    modules['rclpy.node'].Node=Node
    modules['rclpy.qos'].qos_profile_sensor_data=object()
    for module,kind in [('sensor_msgs.msg','Imu'),('geometry_msgs.msg','Twist'),('std_msgs.msg','Bool'),('robot_common_interface.msg','JointCommand')]:
        setattr(modules[module],kind,message)
    original={name:sys.modules.get(name) for name in modules}
    sys.modules.update(modules)
    data=json.loads((ROOT/'config/calibration.template.json').read_text())
    data.update(robot_id='MOCK_NOT_A_ROBOT',calibrated=True,rotation_body_from_imu=[[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]],imu_world_up='ENU',
                kp=[80.]*12,kd=[2.]*12,fault_kd=[2.]*12,joint_lower_urdf=[-10.]*12,joint_upper_urdf=[10.]*12,max_target_step_rad=[10.]*12)
    for entry in data['joint_mapping']:
        entry['sdk_to_urdf_sign']=1;entry['sdk_to_urdf_offset_rad']=0.
    old_argv=sys.argv;old_monotonic=app.time.monotonic;old_sleep=app.time.sleep
    try:
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'synthetic.json';path.write_text(json.dumps(data))
            sys.argv=['ros2_node.py','--calibration',str(path),'--duration','4.5']+(['--publish'] if publish else [])
            app.time.monotonic=lambda:sim['now'];app.time.sleep=lambda seconds:None
            if competing:
                try:app.main()
                except RuntimeError as error:assert 'publisher' in str(error)
                else:raise AssertionError('Did not refuse existing controller')
                assert not sim['packets'];return
            status=app.main()
        node=sim['nodes'][0]
        packets=sim['packets'].get('/joint_actuator_commands',[])
        if not publish:
            assert not packets and node.motor is None and status==0
            assert len(sim['packets']['/flat2400/target_preview'])>200
        elif stale:
            assert status==2 and 'stale' in node.fault
            assert packets[-1].kp==[0.]*12 and packets[-1].kd==[2.]*12
            first_damping=next(i for i,p in enumerate(packets) if p.kp==[0.]*12)
            assert all(p.kp==[0.]*12 for p in packets[first_damping:])
        else:
            assert status==0 and len(packets)>200 and abs(node.vx-.5)<1e-6
            assert packets[-1].kp==[0.]*12
            assert any(p.kp==[80.]*12 for p in packets)
        for p in packets:
            assert p.name==names and len(p.position)==12 and len(p.velocity)==12 and len(p.effort)==12
    finally:
        sys.argv=old_argv;app.time.monotonic=old_monotonic;app.time.sleep=old_sleep
        for name,old in original.items():
            if old is None:sys.modules.pop(name,None)
            else:sys.modules[name]=old


if __name__=='__main__':
    run();run(publish=True);run(publish=True,stale=True);run(publish=True,competing=True)
    print(json.dumps(dict(shadow_no_motor_publisher=True,publish_sdk_packet_and_ramp=True,
                          stale_input_latches_damping=True,existing_controller_rejected=True,
                          transport='MOCK ONLY',hardware_tested=False),indent=2))
