"""Synthetic checks only. Do not open any acquisition files."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from research.geometry import col_mesh as r, col_design


class ReductionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fields = col_design.design(np.tile(np.eye(216),(3,1,1)),np.ones(3)/3)
        cls.cell = np.arange(216).repeat(48)
        cls.vol = np.full(len(cls.cell),1./48)
        cls.q = r.voxel_centers()[cls.cell]

    def test_mesh_units_and_centers(self):
        rows,audit = r.geometry(self.fields,self.q,self.vol,self.cell)
        self.assertEqual(len(rows),128)
        for rec in rows:
            self.assertAlmostEqual(rec['volume_error_cm3'],0.)
            self.assertAlmostEqual(rec['nominal_z_mm'],55-rec['top_mm'])
            self.assertAlmostEqual(rec['mesh_volume_cm3'],5+4*(rec['corner']%2))
            self.assertAlmostEqual(rec['centroid_error_mm'],0.)
            self.assertEqual(rec['multiplier'],2 if rec['corner']<2 else 4)
        self.assertAlmostEqual(audit['max_pair_centroid_shift_mm'],0.)
        json.dumps(audit,allow_nan=False)

    def test_centroid_shift_and_invalid_geometry(self):
        q=self.q.copy()
        q[:,0]+=.1*q[:,0]
        rows,audit=r.geometry(self.fields,q,self.vol,self.cell)
        self.assertAlmostEqual(rows[0]['centroid_error_mm'],.5)
        q[0,0]+=15
        with self.assertRaises(ValueError):
            r.geometry(self.fields,q,self.vol,self.cell)
        with self.assertRaises(ValueError):
            r.geometry(self.fields,self.q,self.vol,self.cell[::-1])
        with self.assertRaises(ValueError):
            r.geometry(self.fields,self.q,self.vol*2,self.cell)
