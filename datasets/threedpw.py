# Multi-HMR
# Copyright (c) 2024-present NAVER Corp.
# CC BY-NC-SA 4.0 license

import os
os.environ["PYOPENGL_PLATFORM"] = "egl"
os.environ['EGL_DEVICE_ID'] = '0'

import warnings
import pickle
import torch
from utils.constants import SMPLX_DIR, SMPL_DIR, ANNOT_DIR, THREEDPW_DIR
import smplx
from tqdm import tqdm
import sys
import numpy as np
from PIL import Image, ImageOps, ImageFile
import random
from utils.image import (
    denormalize_rgb,
    normalize_rgb,
)
ImageFile.LOAD_TRUNCATED_IMAGES = True
from torch.utils.data import Dataset
import roma

class THREEDPW(Dataset):
    def __init__(self,
                 split='test',
                 training=False,
                 img_size=512,
                 root_dir=THREEDPW_DIR,
                 force_build_dataset=0,
                 subsample=1,
                 n_iter=None,
                 crops=[0],
                 flip=1,
                 multi_entry_detection=0,
                 n=-1,
                 *args, **kwargs
                 ):
        super().__init__()
        
        self.name = '3dpw'
        self.annotations_dir = ANNOT_DIR
        self.training = training
        self.img_size = img_size
        self.subsample = subsample
        self.n_iter = n_iter
        self.crops = crops
        self.flip = flip
        self.multi_entry_detection = bool(multi_entry_detection)

        assert split in ['train', 'validation', 'test']
        
        self.root_dir = root_dir
        self.split = split
        self.image_dir = os.path.join(self.root_dir, 'imageFiles')
        self.annot_file = os.path.join(self.annotations_dir, f"{self.name}_{split}.pkl")
        self.force_build_dataset = force_build_dataset

        self.annots = None
        if self.force_build_dataset or not os.path.isfile(self.annot_file):
            self.annots = self.build_dataset()
        if self.annots is None:
            with open(self.annot_file, 'rb') as f:
                self.annots = pickle.load(f)

        self.imagenames = list(self.annots.keys())
        self.imagenames.sort()

        if n >= 0:
            self.imagenames = self.imagenames[:n]

        if self.subsample > 1:
            self.imagenames = [self.imagenames[k] for k in np.arange(0,len(self.imagenames),self.subsample).tolist()]

    def __len__(self):
        if self.training:
            return self.n_iter
        else:
            return len(self.imagenames)

    @torch.no_grad()
    def build_dataset(self):
        print(f"Building annotation file for: {self.name} - {self.split}")

        imagename2annot = {}

        smpl_layer_male = smplx.create(SMPL_DIR, 'smpl', gender='male')
        smpl_layer_female = smplx.create(SMPL_DIR, 'smpl', gender='female')

        fns = os.listdir(os.path.join(self.root_dir, 'sequenceFiles', self.split))
        fns.sort()

        for fn in tqdm(fns):
            with open(os.path.join(self.root_dir, 'sequenceFiles', self.split, fn), 'rb') as f:
                metadata = pickle.load(f, encoding='latin1')

            K = metadata['cam_intrinsics']
            focal = np.asarray([K[0,0], K[1,1]])
            princpt = np.asarray([K[0,-1], K[1,-1]])

            seq_len = len(metadata['poses'][0])
            n_person = len(metadata['genders'])
            for k in range(seq_len):
                seq_name = fn.replace('.pkl', '')
                img_path = os.path.join(seq_name, f"image_{k:05d}.jpg")

                if not os.path.exists(os.path.join(self.image_dir, img_path)):
                    continue

                width, height = Image.open(os.path.join(self.image_dir, img_path)).size

                T = metadata['cam_poses'][k]
                R, t = T[:3,:3], T[:3,-1]
                
                persons = []
                for i in range(n_person):
                    valid = metadata['campose_valid'][i][k]
                    if valid == 0:
                        continue
                    poses = metadata['poses'][i][k].reshape(24,3)
                    trans = metadata['trans'][i][k]
                    shape = metadata['betas'][i][:10]
                    gender = metadata['genders'][i]
                    gender_ = 'male' if gender == 'm' else 'female'

                    body_pose = poses[1:]
                    root_pose = poses[0]
                    root_pose = roma.rotvec_to_rotmat(torch.Tensor(root_pose)).numpy()
                    root_pose = R @ root_pose
                    root_pose = roma.rotmat_to_rotvec(torch.Tensor(root_pose)).numpy()

                    smpl_layer_ = smpl_layer_male if gender_ == 'male' else smpl_layer_female
                    out = smpl_layer_(global_orient=torch.from_numpy(root_pose).reshape(1,-1).float(),
                                      body_pose=torch.from_numpy(body_pose).reshape(1,-1).float(),
                                      betas=torch.from_numpy(shape).reshape(1,-1).float()
                                    )
                    v3d, j3d = out.vertices.numpy().reshape(-1,3), out.joints.numpy().reshape(-1,3)
                    mesh_cam, joint_cam = v3d + trans.reshape(1,3), j3d + trans.reshape(1,3)

                    root_cam = joint_cam[0,None,:]
                    mesh_cam = mesh_cam - root_cam + np.dot(R, root_cam.transpose(1,0)).transpose(1,0) + t

                    trans = (mesh_cam - v3d)[0]

                    person = {
                        'smpl_root_pose': root_pose.reshape(1,3).astype(np.float32),
                        'smpl_body_pose': body_pose.reshape(23,3).astype(np.float32),
                        'smpl_shape': shape.reshape(10).astype(np.float32),
                        'smpl_transl': trans.reshape(3).astype(np.float32),
                        'smpl_gender': gender_,
                    }
                    persons.append(person)
                
                if len(persons) > 0:
                    imagename2annot[img_path] = {
                            'focal': focal.astype(np.float32).reshape(2),
                            'princpt': princpt.astype(np.float32).reshape(2),
                            'size': np.asarray([width, height]).astype(np.int32).reshape(2),
                            'humans': persons
                        }

        os.makedirs(os.path.dirname(self.annot_file), exist_ok=True)
        print(f"Saving into {self.annot_file}")
        with open(self.annot_file, 'wb') as f:
            pickle.dump(imagename2annot, f, protocol=pickle.HIGHEST_PROTOCOL)

        return imagename2annot

    def __getitem__(self, idx):
        if self.training:
            idx = random.choices(range(len(self.imagenames)))[0]
        else:
            pass
        imagename = self.imagenames[idx]
        annot = self.annots[imagename].copy()
        annot['imagename'] = imagename

        img_path = os.path.join(self.image_dir, imagename)
        img_pil = Image.open(img_path)
        if img_pil.mode != 'RGB':
            img_pil = img_pil.convert('RGB')

        real_width, real_height = annot['size']

        K = np.eye(3)
        princpt = annot['princpt'].copy()
        princpt_width, princpt_height = princpt[0]/real_width, princpt[1]/real_height
        K[[0,1],[-1,-1]] = self.img_size * np.asarray([princpt_width, princpt_height])
        focal = annot['focal'].copy()
        K[[0,1],[0,1]] = focal / (max([real_width, real_height]) / self.img_size)

        flip = self.flip and random.choice([0,1]) and self.training
        if flip:
            img_pil = ImageOps.mirror(img_pil)
            K[0,-1] = self.img_size - K[0,-1]


        crop = random.choice(self.crops) if self.training else 0
        if crop == 0:
            img_pil = ImageOps.contain(img_pil, (self.img_size, self.img_size))
            img_pil = ImageOps.pad(img_pil, size=(self.img_size, self.img_size))
        else:
            raise NameError

        img_array = np.asarray(img_pil)
        img_array = normalize_rgb(img_array, imagenet_normalization=1)

        annot['K'] = K
        annot.pop('princpt')
        annot.pop('focal')

        _humans = annot['humans'].copy()
        annot.pop('humans')
        if self.training:
            humans = [hum for hum in _humans if hum['smpl_transl'][-1] > 0.01]
        else:
            humans = [hum for hum in _humans]
        l_dist = [hum['smpl_transl'][-1] for hum in humans]
        indexed_lst = list(enumerate(l_dist))
        sorted_indexed = sorted(indexed_lst, key=lambda x: x[1], reverse=False)
        sorted_indices = [index for index, value in sorted_indexed]
        annot['humans'] = [humans[h_idx] for h_idx in sorted_indices]
        
        for hum in annot['humans']:
            hum['smpl_gender_id'] = np.asarray({'male': 1, 'female': 2}[hum['smpl_gender']])

        if flip:
            humans = []
            for hum in annot['humans']:
                _hum = hum.copy()
                for z in ['smpl_root_pose', 'smpl_body_pose', 'smpl_transl']:
                    _hum.pop(z)

                _hum['smpl_transl'] = hum['smpl_transl'].copy()
                _hum['smpl_transl'][0] = - hum['smpl_transl'][0]

                _pose = hum['smpl_root_pose'].copy()
                _pose[:, 1:3] *= -1
                _hum['smpl_root_pose'] = _pose

                _pose = hum['smpl_body_pose'].copy()
                orig_flip_pairs = ((0,1), (3,4), (6,7), (9,10), (12,13), (15,16), (17,18), (19,20), (21,22))
                for pair in orig_flip_pairs:
                    _pose[pair[0], :], _pose[pair[1], :] = _pose[pair[1], :].copy(), _pose[pair[0], :].copy()
                _pose[:, 1:3] *= -1
                _hum['smpl_body_pose'] = _pose

                humans.append(_hum)

            annot.pop('humans')
            annot['humans'] = humans

        return img_array, annot

    def __repr__(self):
        return f"{self.name}: split={self.split} - N={len(self.imagenames)}"

def collate_fn(x, *args, **kwargs):
    y = {}

    bs = len(x)

    img_array = torch.from_numpy(np.stack([x[i][0] for i in range(bs)])).float()
    y['imagename'] = np.stack([x[i][1]['imagename'] for i in range(bs)])
    
    y['K'] = torch.from_numpy(np.stack([x[i][1]['K'] for i in range(bs)])).float()
    
    y['n_humans'] = torch.from_numpy(np.stack([len(x[i][1]['humans']) for i in range(bs)])).float()
    max_persons = int(max(y['n_humans']))

    l_valid_humans = []
    for i in range(bs):
        n_humans = len(x[i][1]['humans'])
        valid_humans = np.concatenate([np.ones(n_humans), np.zeros(max_persons - n_humans)])
        l_valid_humans.append(valid_humans)
    y['valid_humans'] = torch.from_numpy(np.stack(l_valid_humans)).float()

    all_keys = []
    key2shape = {}
    for i in range(bs):
        for h in range(len(x[i][1]['humans'])):
            keys = list(x[i][1]['humans'][h].keys())
            for k in keys:
                if isinstance(x[i][1]['humans'][h][k], np.ndarray):
                    all_keys.append(k)
                    key2shape[k] = x[i][1]['humans'][h][k].shape

    all_keys = list(set(all_keys))

    for k in all_keys:
        l_values = []
        for i in range(bs):
            if len(x[i][1]['humans']) == 0:
                _shape = [0] + list(key2shape[k])
                value = np.zeros(_shape).astype(np.float32)
            else:
                value = np.stack([z[k] for z in x[i][1]['humans']])

            shape = list(value.shape)
            shape[0] = max_persons - value.shape[0]
            value = np.concatenate([value, np.zeros(shape)])                    
            l_values.append(value)
        
        y_k = np.stack(l_values)
        y_k = torch.from_numpy(y_k).float()
        
        y[k] = y_k

    return img_array, y
    
@torch.no_grad()
def visualize(i=50, img_size=800):
    model_male = smplx.create(SMPL_DIR, 'smpl', gender='male', num_betas=10)
    model_female = smplx.create(SMPL_DIR, 'smpl', gender='female', num_betas=10)

    dataset = THREEDPW(split='test', force_build_dataset=0, img_size=img_size)
    print(dataset)
    
    img_array, annot = dataset.__getitem__(i)

    img_array = denormalize_rgb(img_array)
    verts_list = []
    for person in annot['humans']:
        _model = model_female if person['smpl_gender'] == 'female' else model_male
        verts = _model(
                global_orient=torch.from_numpy(person['smpl_root_pose']).reshape(1,-1),
                body_pose=torch.from_numpy(person['smpl_body_pose']).reshape(1,-1),
                betas=torch.from_numpy(person['smpl_shape']).reshape(1,-1),
                transl=torch.from_numpy(person['smpl_transl']).reshape(1,-1),
                ).vertices.cpu().numpy().reshape(-1,3)
        verts_list.append(verts)
    faces_list = [model_male.faces for _ in annot['humans']]
    from utils import render_meshes, demo_color
    _color = [demo_color[0] for _ in annot['humans']]
    pred_rend_array = render_meshes(img_array.copy(), 
                                            verts_list,
                                            faces_list,
                                            {'focal': annot['K'][[0,1],[0,1]],
                                             'princpt': annot['K'][[0,1],[-1,-1]]},
                                            alpha=0.7,
                                            color=_color)
    img_array = np.concatenate([img_array, np.asarray(pred_rend_array)], 1)

    fn = f"{dataset.name}_{dataset.split}_{i}.jpg"
    Image.fromarray(img_array).save(fn)
    print(f"open {fn}")
    return 1

def create_annots(splits=['train', 'validation', 'test']):
    for split in splits:
        dataset = THREEDPW(split=split, force_build_dataset=1)

if __name__ == "__main__":
    exec(sys.argv[1])
