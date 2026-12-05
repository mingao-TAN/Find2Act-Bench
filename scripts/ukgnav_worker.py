"""UKGNav core in its original Python environment; no Habitat simulator is created.

Executes the upstream frontier selector, VLM detector/checker, FMM and DCLP
weights. This demo adapter supplies metric RGB-D / observed occupancy in place
of Habitat sensors and translates upstream decisions into physical base speeds.
"""
import argparse
import ast
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from scipy.optimize import least_squares
from fetch_dispose_policy_targets import TARGET_NAMES, DEFINITIONS, ALIASES, detection_prompt

import cv2
import numpy as np
import skimage
import skimage.morphology
import torch

parser = argparse.ArgumentParser()
parser.add_argument('--source', default=os.environ.get('B1K_UKGNAV_SOURCE', str(Path(__file__).resolve().parents[1]/'upstream/UKGNav_V7_star')))
parser.add_argument('--output', required=True)
parser.add_argument('--model', default='qwen3-vl:8b-instruct')
parser.add_argument('--initial-scan', type=int, default=19)
parser.add_argument('--depth-only', action='store_true', help='Build observed occupancy and local ranges only from public RGB-D')
parser.add_argument('--goal-category', choices=[*TARGET_NAMES,'trash_can'], default='cola_bottle')
args = parser.parse_args()
if args.depth_only:np.random.seed(0)
SOURCE = Path(args.source); OUT = Path(args.output); OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(SOURCE))
from src.utils.vlm import Goal_Agnet
from src.utils.fmm.fmm_planner import FMMPlanner
from src.utils.fmm import pose_utils as pu
from src.utils.map import remove_small_frontiers
from src.dclp_controller.policy import DCLPPolicy
from src.dclp_controller.obs import build_dclp_observation
from src.dclp_controller.local_controller import clip_action_to_limits

# Load these exact upstream methods without initializing unused SAM / LightGlue
# or scene-graph networks. The running HM3D main disables scene-graph updating.
tree = ast.parse((SOURCE/'src/graph/graph.py').read_text())
graph = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Graph')
methods = [n for n in graph.body if isinstance(n, ast.FunctionDef) and n.name in ('get_goal','get_traversible')]
module = ast.Module(body=methods, type_ignores=[]); ast.fix_missing_locations(module)
scope = dict(np=np, torch=torch, copy=copy, skimage=skimage, FMMPlanner=FMMPlanner,
             pu=pu, remove_small_frontiers=remove_small_frontiers)
exec(compile(module, str(SOURCE/'src/graph/graph.py'), 'exec'), scope)

def wrap(x): return math.atan2(math.sin(x), math.cos(x))

class BehaviorGoalAgent(Goal_Agnet):
    def get_checker_prompt(self,*args,**kwargs):
        # Adapt the upstream real-image wording to this benchmark's simulator
        # camera. A rendered physical asset is valid; a picture of one is not.
        goal=str(self.goal_name or '')
        if goal in DEFINITIONS:
            definition=(self.checker_definitions or {}).get(goal,goal)
            return ('You are checking an RGB camera crop from a robotics simulator. '
                    f'Does the crop contain a three-dimensional {goal}? {definition} '
                    'Judge the shape, container structure and visible label. '
                    'Reject paintings, posters, screen images and shadows of objects. '
                    'Do not reject an actual scene object because the camera image is rendered. '
                    'Answer exactly YES or NO.')
        return super().get_checker_prompt(*args,**kwargs)

    def _crop_bbox_margin(self,rgb,bbox_xyxy,margin=30):
        # Preserve the original 30-native-pixel context after VLM upsampling.
        # A fixed 30 pixels on the enlarged frame discards most table context.
        picture=self.to_pil_image(rgb)
        scale=max(1,min(picture.size)/256.) if args.depth_only else 1.
        return super()._crop_bbox_margin(picture,bbox_xyxy,margin=round(margin*scale))

class Navigation:
    def __init__(self):
        self.n=720; self.res=.05; self.offset=np.array([18.,18.])
        self.obstacle=np.zeros((self.n,self.n), np.uint8)
        self.explored=np.zeros_like(self.obstacle)
        self.visited=np.zeros_like(self.obstacle)
        self.frontier_block_mask=np.zeros_like(self.obstacle)
        self.selector=SimpleNamespace(map_resolution=5, map_size_cm=3600,
            visited=np.zeros_like(self.obstacle), navigate_steps=0, current_frontier=None)
        self.selector.agent=SimpleNamespace(been_stuck=False, visited_vis=self.visited,
            frontier_block_mask=self.frontier_block_mask, _blocked_frontier_rcs=[])
        self.selector.get_traversible=scope['get_traversible'].__get__(self.selector)
        self.frontier=None; self.frontier_age=0; self.recent=[]
        self.target=None; self.target_samples=[]; self.detections=[]; self.confirmations=0
        self.reacquisition=[]
        self.tick=0; self.last_bbox=None; self.last_detect_pose=None
        self.scan_left=args.initial_scan; self.last_position=None; self.stuck=0
        self.policy=DCLPPolicy(gpu_fraction=.03)
        self.v=0.;self.w=0.
        self.vlm=BehaviorGoalAgent(base_url='http://127.0.0.1:11435/v1/', api_key='ollama',
            vlm_model=args.model, checker_mode='crosscheck',
            checker_categories=list(DEFINITIONS),checker_definitions=DEFINITIONS,
            checker_aliases=ALIASES)
        self.vlm.reset('object','cola_bottle','cola_bottle')
        self.vlm.prompt=('Locate the real Coca-Cola / cola bottle, with a transparent or dark body and red-and-white label. '
            'Do not box cups, cans, orange juice bottles, or an entire table. '
            'Return ONLY a JSON list: [{"label":"cola_bottle","bbox":[x1,y1,x2,y2]}], '
            'coordinates normalized to 0..1000. If no cola bottle is visible return [].')
        self.vlm.set_checker_viz(str(OUT/'checker'))
        self.log=(OUT/'decisions.jsonl').open('w',buffering=1)
        self.goal_category='cola_bottle'
        self.set_goal(args.goal_category)

    def set_goal(self,category):
        if category not in [*TARGET_NAMES,'trash_can']:raise ValueError(category)
        self.goal_category=category
        self.target=None;self.target_samples=[];self.confirmations=0;self.reacquisition=[]
        self.detections=[];self.last_bbox=None;self.last_position=None
        self.frontier=None;self.frontier_age=0;self.stuck=0;self.scan_left=args.initial_scan
        self.v=0.;self.w=0.
        self.vlm.checker_categories=list(DEFINITIONS)
        self.vlm.reset('object',category,category)
        self.vlm.prompt=detection_prompt(category)

    def rc(self, xy):
        col,row=np.rint((np.asarray(xy)+self.offset)/self.res).astype(int)
        return int(np.clip(row,0,self.n-1)),int(np.clip(col,0,self.n-1))

    def xy(self, rc): return np.array([rc[1],rc[0]])*self.res-self.offset

    def update_map(self, packet):
        pose=packet['base_pose'];r,c=self.rc(pose[:2])
        cv2.circle(self.visited,(c,r),2,1,-1)
        # Scans are simulated local range measurements, not a scene map. Use
        # three sensor heights so both low obstacles and table surfaces appear.
        if not args.depth_only:
            scans=packet['scans'];angles=pose[2]+np.linspace(-math.pi,math.pi,540,endpoint=False)
            ends=pose[:2]+np.stack((np.cos(angles),np.sin(angles)),axis=1)*scans[:,None]
            for distance,xy in zip(scans,ends):
                rr,cc=self.rc(xy);cv2.line(self.explored,(c,r),(cc,rr),1,1)
                if distance<5.95:self.obstacle[rr,cc]=1
        depth=packet['depth']; K=packet['K']; R=packet['camera_R']; t=packet['camera_t']
        stride=2 if args.depth_only else 5
        vv,uu=np.mgrid[0:depth.shape[0]:stride,0:depth.shape[1]:stride];d=depth[::stride,::stride]
        good=np.isfinite(d)&(d>.15)&(d<6.)
        points=np.stack(((uu-K[0,2])*d/K[0,0],-(vv-K[1,2])*d/K[1,1],-d),axis=-1)[good]
        world=points@R.T+t
        if args.depth_only:
            # Only measured camera rays mark explored space. Unseen directions
            # are not treated as a simulated 360-degree range measurement.
            origin_r,origin_c=self.rc(t[:2])
            for point in world:
                if point[2]<-.15 or point[2]>1.8:continue
                rr,cc=self.rc(point[:2]);cv2.line(self.explored,(origin_c,origin_r),(cc,rr),1,1)
        # Omit the robot's known footprint. No object identity is used here.
        good=(np.linalg.norm(world[:,:2]-pose[:2],axis=1)>.48)&(world[:,2]>.12)&(world[:,2]<1.65)
        obs=world[good]
        ij=np.rint((obs[:,:2]+self.offset)/self.res).astype(int)
        valid=np.all((ij>=0)&(ij<self.n),axis=1);ij=ij[valid]
        if len(ij):
            counts=np.zeros_like(self.obstacle,np.int32);np.add.at(counts,(ij[:,1],ij[:,0]),1)
            self.obstacle[counts>=2]=1
        cv2.circle(self.explored,(c,r),7,1,-1)
        # These cells are occupied by the known current robot, not obstacles.
        cv2.circle(self.obstacle,(c,r),5,0,-1)
        # Collision footprint adaptation: upstream frontier dilation adds 0.20 m.
        inflated=cv2.dilate(self.obstacle,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9)))
        full=np.zeros((1,4,self.n,self.n),np.float32);full[0,0]=inflated;full[0,1]=self.explored
        self.selector.full_map=torch.from_numpy(full)
        self.selector.full_pose=torch.tensor([[pose[0]+18,pose[1]+18,math.degrees(pose[2])]],dtype=torch.float32)
        self.selector.navigate_steps=self.tick
        self.traversible=(cv2.dilate(self.obstacle,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(17,17)))==0)&(self.explored>0)
        cv2.circle(self.traversible.view(np.uint8),(c,r),5,1,-1)
        if args.depth_only:
            angles=pose[2]+np.linspace(-math.pi,math.pi,540,endpoint=False)
            distances=np.arange(.45,6.01,.05)
            rays=pose[:2]+np.stack((np.cos(angles),np.sin(angles)),axis=1)[:,None,:]*distances[None,:,None]
            cells=np.rint((rays+self.offset)/self.res).astype(int)
            xs=np.clip(cells[:,:,0],0,self.n-1);ys=np.clip(cells[:,:,1],0,self.n-1)
            hit=self.obstacle[ys,xs]>0
            first=np.argmax(hit,axis=1)
            packet['scans']=np.where(hit.any(axis=1),distances[first],6.).astype(np.float32)

    def detect(self,p):
        rgb=p['rgb']
        # Keep the benchmark sensor at its native resolution. Upsampling before
        # the VLM avoids inaccurate grounding on tiny 256-pixel image tokens;
        # map boxes back before sampling the original depth image.
        scale=3 if args.depth_only and max(rgb.shape[:2])<=256 else 1
        vlm_rgb=cv2.resize(rgb,(rgb.shape[1]*scale,rgb.shape[0]*scale),interpolation=cv2.INTER_CUBIC) if scale>1 else rgb
        boxes=self.vlm.get_bbox(vlm_rgb);accepted=[]
        for b in boxes:
            x1,y1,x2,y2=[int(value/scale) for value in b['bbox_px']]
            x1,x2=np.clip([x1,x2],0,rgb.shape[1]);y1,y2=np.clip([y1,y2],0,rgb.shape[0])
            if x2-x1<5 or y2-y1<7:continue
            self.vlm.set_checker_ctx(step=self.tick,goal=self.goal_category)
            if not self.vlm.get_checker(vlm_rgb,b['bbox_px']):continue
            # Bottle-center depth, in the native camera resolution. Background
            # pixels are excluded with a central, robust depth window.
            u=(x1+x2)/2.;v=(y1+y2)/2.
            patch=p['depth'][y1:y2,x1:x2]
            vals=patch[np.isfinite(patch)&(patch>.15)&(patch<8.)]
            if len(vals)<4:continue
            # A narrow bottle box contains substantial background (including
            # through transparent glass). Use its front depth quantile rather
            # than the central median; consistency is checked across views.
            z=float(np.percentile(vals,20));K=p['K']
            cam=np.array([(u-K[0,2])*z/K[0,0],-(v-K[1,2])*z/K[1,1],-z])
            xyz=p['camera_R']@cam+p['camera_t']
            if not (.02 if self.goal_category=='trash_can' else .2)<xyz[2]<1.5:continue
            geometry=None
            if self.goal_category=='trash_can':
                # The depth of a bin's front wall is not its opening center.
                # Fit the visible cylindrical wall using only boxed RGB-D rays.
                vv,uu=np.mgrid[y1:y2,x1:x2];dd=p['depth'][y1:y2,x1:x2]
                valid=np.isfinite(dd)&(dd>.15)&(np.abs(dd-z)<.3)
                cloud=np.stack(((uu-K[0,2])*dd/K[0,0],-(vv-K[1,2])*dd/K[1,1],-dd),axis=-1)[valid]
                cloud=cloud@p['camera_R'].T+p['camera_t']
                cloud=cloud[(cloud[:,2]>.06)&(cloud[:,2]<.32)]
                if len(cloud)>=30:
                    xy=cloud[:,:2];direction=xyz[:2]-p['camera_t'][:2];direction/=max(np.linalg.norm(direction),1e-6)
                    center=xyz[:2]+.15*direction
                    fit=least_squares(lambda value:np.linalg.norm(xy-value[:2],axis=1)-value[2],
                        [*center,.16],bounds=([*(center-.3),.08],[*(center+.3),.28]),
                        loss='soft_l1',f_scale=.01,max_nfev=100)
                    residual=float(np.median(np.abs(fit.fun)))
                    if fit.success and .10<fit.x[2]<.25 and residual<.02:
                        xyz[:2]=fit.x[:2];geometry=dict(method='RGB-D cylinder fit',radius_m=float(fit.x[2]),median_residual_m=residual)
            accepted.append({'bbox':[int(x1),int(y1),int(x2),int(y2)],'xyz':xyz.tolist(),'depth_m':z,'geometry':geometry})
        if accepted:
            hit=min(accepted,key=lambda d:np.linalg.norm(np.asarray(d['xyz'])[:2]-p['base_pose'][:2]))
            point=np.asarray(hit['xyz'])
            if self.target is not None and np.linalg.norm(point[:2]-self.target[:2])>=.45:
                self.reacquisition.append(point);self.reacquisition=self.reacquisition[-3:]
                if len(self.reacquisition)>=2 and np.linalg.norm(self.reacquisition[-1][:2]-self.reacquisition[-2][:2])<.20:
                    self.target_samples=[];self.target=None;self.confirmations=0
            if self.target is None or np.linalg.norm(point[:2]-self.target[:2])<.45:
                self.target_samples.append(point);self.target_samples=self.target_samples[-6:]
                self.target=np.median(self.target_samples,axis=0);self.confirmations+=1
                self.last_bbox=hit['bbox'];self.last_detect_pose=p['base_pose'].copy();self.last_detection_tick=self.tick
        self.detections=accepted
        return accepted

    def fmm_waypoint(self,goal,pose):
        r,c=self.rc(pose[:2]);rr,cc=self.rc(goal)
        trav=self.traversible.copy()
        if args.depth_only:
            # A camera can see through furniture gaps into disconnected free
            # regions. Keep FMM goals in the robot's observed reachable component.
            # skfmm propagates over edge-adjacent cells. Diagonal-only contact
            # between free regions must not be mistaken for a valid passage.
            _,components=cv2.connectedComponents(trav.astype(np.uint8),connectivity=4)
            label=components[r,c]
            if label==0:return None
            trav=components==label
        if not trav[rr,cc]:
            ys,xs=np.where(trav)
            if not len(ys):return None
            idx=np.argmin((ys-rr)**2+(xs-cc)**2);rr,cc=int(ys[idx]),int(xs[idx])
        planner=FMMPlanner(trav.astype(np.uint8),step_size=10);planner.set_goal([rr,cc])
        if planner.fmm_dist[r,c]>=planner.fmm_dist.max()-.1:return None
        current=(float(r),float(c))
        # Walk upstream FMM short-term goals to a local 0.5 m lookahead.
        for _ in range(2):
            nr,nc,replan,stop=planner.get_short_term_goal(current,decrease_stop_cond=.4)
            if replan:break
            current=(nr,nc)
            if stop:break
        return self.xy(current)

    def approach_goal(self,pose):
        ys,xs=np.where(self.traversible)
        points=np.stack((xs,ys),axis=1)*self.res-self.offset
        radii=np.linalg.norm(points-self.target[:2],axis=1)
        valid=(radii>.78)&(radii<1.03)
        points=points[valid]
        if not len(points):return None
        # No manipulation pose or object ground truth is supplied. Choose an
        # observed free stop position in the one-meter ring of the visual estimate.
        costs=np.linalg.norm(points-pose[:2],axis=1)+2*np.abs(np.linalg.norm(points-self.target[:2],axis=1)-.9)
        for index in np.argsort(costs)[::max(1,len(costs)//120)][:120]:
            wp=self.fmm_waypoint(points[index],pose)
            if wp is not None:return points[index]
        return None

    def decide(self,p):
        self.tick+=1;pose=p['base_pose'];self.update_map(p)
        if self.last_position is not None and np.linalg.norm(pose[:2]-self.last_position)<.012 and self.v>.07:self.stuck+=1
        else:self.stuck=max(0,self.stuck-1)
        self.last_position=pose[:2].copy()
        if self.tick%2==1 or self.target is not None:
            self.detect(p)
        goal=None;wp=None;stop=False;controller='UKGNav_DCLP';phase='Search'
        if args.depth_only and self.target is not None and self.confirmations==1 and self.tick-getattr(self,'last_detection_tick',-100)<8:
            # Keep the first checked candidate in view for confirmation instead
            # of driving past it while waiting for a second detection.
            bearing=math.atan2(self.target[1]-pose[1],self.target[0]-pose[0])
            return self.finish(p,'Confirm Target','UKGNav_visual_confirmation',0.,
                float(np.clip(1.2*wrap(bearing-pose[2]),-.35,.35)),self.target[:2],None,False)
        if self.target is not None and self.confirmations>=1:
            self.scan_left=0;phase='Approach';goal=self.approach_goal(pose)
            distance=float(np.linalg.norm(self.target[:2]-pose[:2]));bearing=math.atan2(self.target[1]-pose[1],self.target[0]-pose[0]);err=wrap(bearing-pose[2])
            fresh=self.tick-getattr(self,'last_detection_tick',-100)<4
            if .73<distance<1.03 and fresh and self.confirmations>=2:
                phase='Align';controller='UKGNav_visual_alignment';v=0.;w=float(np.clip(1.4*err,-.45,.45))
                if abs(err)<math.radians(7):v=0.;w=0.;stop=True;phase='Stop'
                return self.finish(p,phase,controller,v,w,goal,wp,stop)
            if goal is not None:wp=self.fmm_waypoint(goal,pose)
        elif self.scan_left>0:
            self.scan_left-=1
            return self.finish(p,'Look Around',controller,0.,.68,None,None,False)
        if goal is None:
            phase='Search';self.frontier_age+=1
            reached=self.frontier is not None and np.linalg.norm(self.frontier-pose[:2])<.5
            if self.frontier is None or reached or self.frontier_age>30 or self.stuck>12:
                if self.frontier is not None:
                    rr,cc=self.rc(self.frontier);cv2.circle(self.frontier_block_mask,(cc,rr),12,1,-1)
                selected=scope['get_goal'](self.selector)
                self.frontier=self.xy(selected) if selected is not None else None;self.frontier_age=0;self.stuck=0
            goal=self.frontier
            if goal is not None:wp=self.fmm_waypoint(goal,pose)
        if wp is None:
            return self.finish(p,phase,'UKGNav_FMM_recovery',0.,.55,goal,None,False)
        if phase=='Approach' and goal is not None and (
                np.linalg.norm(goal-pose[:2])<.25 or
                (args.depth_only and np.linalg.norm(goal-pose[:2])<.50 and np.linalg.norm(wp-pose[:2])<.15)):
            # FMM is already at its terminal cell. Face the visual object,
            # rather than steering toward a coincident/behind-cell waypoint.
            wp=self.target[:2].copy()
        delta=wp-pose[:2];err=wrap(math.atan2(delta[1],delta[0])-pose[2])
        # Original learned DCLP actor and exact observation encoder. Represent
        # OG x-y as an equivalent Stage/Habitat x-z tuple for that encoder.
        dclp_pos=np.array([pose[1],0.,-pose[0]],np.float32)
        dclp_goal=np.array([wp[1],0.,-wp[0]],np.float32)
        obs=build_dclp_observation(p['scans'],dclp_pos,pose[2],dclp_goal,self.v,self.w,
            length1=.38,length2=.38,width=.36,max_action=(.28,.7),max_acc=(.8,1.2),already_stage_order=True)
        norm=self.policy.act(obs,deterministic=True)
        v,w=clip_action_to_limits(norm,self.v,self.w,.5,(.28,.7),(.8,1.2))
        if phase=='Approach':
            # As in the HM3D main, confirmed approach uses FMM discrete steering.
            controller='UKGNav_FMM_approach';v=.16 if abs(err)<math.radians(18) else 0.;w=float(np.clip(1.3*err,-.55,.55))
        # Physical footprint guard, based only on the simulated local scanner.
        angles=np.linspace(-math.pi,math.pi,540,endpoint=False)
        front=float(np.min(p['scans'][np.abs(angles)<.30]))
        if front<.55 and v>0:v=0.;controller+='_range_guard'
        if self.stuck>7:
            v=0.;w=.55 if err>=0 else -.55;controller='UKGNav_FMM_recovery'
        return self.finish(p,phase,controller,float(v),float(w),goal,wp,stop)

    def finish(self,p,phase,controller,v,w,goal,wp,stop):
        self.v,self.w=v,w
        r={'decision':self.tick,'phase':phase,'controller':controller,'v_m_s':v,'w_rad_s':w,'stop':stop,
           'estimated_target':self.target.tolist() if self.target is not None else None,
           'confirmations':self.confirmations,'detections':self.detections,
           'goal':np.asarray(goal).tolist() if goal is not None else None,
           'waypoint':np.asarray(wp).tolist() if wp is not None else None,'bbox':self.last_bbox,
           'base_pose':p['base_pose'].tolist(),'stuck':self.stuck,'explored_cells':int(self.explored.sum()),
           'obstacle_cells':int(self.obstacle.sum())}
        self.log.write(json.dumps(r)+'\n')
        canvas=np.full((self.n,self.n,3),50,np.uint8);canvas[self.explored>0]=210;canvas[self.obstacle>0]=20;canvas[self.visited>0]=[40,150,240]
        rr,cc=self.rc(p['base_pose'][:2]);cv2.circle(canvas,(cc,rr),7,(0,200,0),-1)
        for xy,color in [(goal,(255,100,0)),(self.target[:2] if self.target is not None else None,(0,0,255))]:
            if xy is not None:rr,cc=self.rc(xy);cv2.circle(canvas,(cc,rr),6,color,-1)
        cv2.imwrite(str(OUT/'map.png'),canvas[::-1])
        if self.tick%10==0:np.savez_compressed(OUT/f'map_{self.tick:05d}.npz',obstacle=self.obstacle,explored=self.explored,visited=self.visited)
        return r

nav=Navigation()
provenance={'source':str(SOURCE),'reused_methods':['Graph.get_goal','Graph.get_traversible','Goal_Agnet.get_bbox','Goal_Agnet.get_checker','FMMPlanner','DCLPPolicy.act','build_dclp_observation','clip_action_to_limits'],
 'habitat_simulator_created':False,'vla_loaded':False,'model':args.model,'dclp_backend':nav.policy._backend,
 'source_hashes':{f:hashlib.sha256((SOURCE/f).read_bytes()).hexdigest() for f in ['src/graph/graph.py','src/utils/vlm.py','src/utils/fmm/fmm_planner.py','src/dclp_controller/obs.py','src/dclp_controller/policy.py']}}
(OUT/'provenance.json').write_text(json.dumps(provenance,indent=2))
print('UKG_READY',flush=True)
for line in sys.stdin:
    try:
        req=json.loads(line)
        if req.get('close'):break
        if req.get('goal_category'):
            nav.set_goal(req['goal_category']);print('UKG_GOAL_READY',flush=True);continue
        with np.load(req['observation']) as data:p={k:data[k] for k in data.files}
        allowed={'rgb','depth','K','camera_R','camera_t','base_pose'}
        if not args.depth_only:allowed.add('scans')
        assert set(p)==allowed, 'Unexpected privileged observation'
        tick=time.monotonic();result=nav.decide(p);result['worker_wall_seconds']=time.monotonic()-tick
        print('UKG_RESULT '+json.dumps(result),flush=True)
    except Exception as exc:
        import traceback;traceback.print_exc();print('UKG_ERROR '+repr(exc),flush=True)
        raise
nav.policy.close();nav.log.close()
