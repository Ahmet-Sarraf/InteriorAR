"""Wavefront OBJ/MTL yükleme, ağ öznitelikleri ve model önbelleği."""

import os
import cv2
import numpy as np

# Kopyalama veya yeniden oluşturma sırasında OBJ dosyalarını tekrar ayrıştırmamak için bellek önbelleği
_MODEL_CACHE = {}


class OBJModel:
    """Saf Python/NumPy tabanlı hafif Wavefront OBJ ayrıştırıcı ve vektörize 3B ağ (mesh) sınıfı."""
    def __init__(self, obj_path):
        self.vertices = []
        self.faces = []      # 0-tabanlı köşe indis dizileri listesi
        self.face_materials = []
        self.materials = {}  # materyal_adı: 0..255 aralığında (B, G, R)
        self.current_mat = None
        self.base_hull_3d = None

        self._load_obj(obj_path)
        self._center_and_normalize()
        self._precompute_face_attributes()

    def _load_obj(self, obj_path):
        """OBJ dosyasından köşe (v), yüzey (f) ve materyal (mtllib/usemtl) tanımlarını okur."""
        if not os.path.exists(obj_path):
            raise FileNotFoundError(f"Model file not found: {obj_path}")

        base_dir = os.path.dirname(obj_path)

        with open(obj_path, 'r', encoding='utf-8', errors='ignore') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue

                parts = line.split()
                if parts[0] == 'mtllib' and len(parts) > 1:
                    mtl_file = os.path.join(base_dir, parts[1])
                    self._load_mtl(mtl_file)
                elif parts[0] == 'usemtl' and len(parts) > 1:
                    self.current_mat = parts[1]
                elif parts[0] == 'v' and len(parts) >= 4:
                    vx, vy, vz = float(parts[1]), float(parts[2]), float(parts[3])
                    self.vertices.append([vx, vy, vz])
                elif parts[0] == 'f' and len(parts) >= 4:
                    # OBJ indisleri 1-tabanlıdır; negatif indisler mevcut köşe sayısına göre sondan sayılır
                    face_v = []
                    for p in parts[1:]:
                        idx = int(p.split('/')[0])
                        face_v.append(idx - 1 if idx > 0 else len(self.vertices) + idx)
                    if len(face_v) >= 3:
                        self.faces.append(np.array(face_v, dtype=np.int32))
                        self.face_materials.append(self.current_mat)

        self.vertices = np.array(self.vertices, dtype=np.float32)

    def _load_mtl(self, mtl_path):
        """MTL dosyasındaki diffuse (Kd) materyal renklerini OpenCV BGR formatına çevirerek yükler."""
        if not os.path.exists(mtl_path):
            return
        curr_mat = None
        with open(mtl_path, 'r', encoding='utf-8', errors='ignore') as f:
            for line in f:
                parts = line.strip().split()
                if not parts or line.startswith('#'):
                    continue
                if parts[0] == 'newmtl' and len(parts) > 1:
                    curr_mat = parts[1]
                elif parts[0] == 'Kd' and len(parts) >= 4 and curr_mat:
                    # Wavefront RGB [0..1] değerlerini OpenCV BGR [0..255] aralığına dönüştür
                    r, g, b = float(parts[1]), float(parts[2]), float(parts[3])
                    self.materials[curr_mat] = (int(b * 255), int(g * 255), int(r * 255))

    def _center_and_normalize(self):
        """Köşeleri orijin etrafında ortalar, en büyük boyutu 1.0'a ölçekler ve taban dışbükey zarfını çıkarır."""
        if len(self.vertices) == 0:
            self.dimensions = np.array([1.0, 1.0, 1.0], dtype=np.float32)
            return
        min_vals = np.min(self.vertices, axis=0)
        max_vals = np.max(self.vertices, axis=0)
        center = (min_vals + max_vals) / 2.0
        self.vertices -= center

        scale = np.max(max_vals - min_vals)
        if scale > 0:
            self.vertices /= scale

        # Normalize edilmiş 3B sınır boyutları (genişlik X, yükseklik Y, derinlik Z)
        self.dimensions = (max_vals - min_vals) / (scale if scale > 0 else 1.0)

        # Zemin düzleminde (y = -dy/2) gerçek 2B XZ dışbükey zarf (convex hull) taban izini hesapla.
        # cv2.convexHull sayısal kararlılığı için noktalar geçici olarak 1000x ölçeklenir.
        dx, dy, dz = self.dimensions
        y_floor = -float(dy) * 0.5
        xz_pts = (self.vertices[:, [0, 2]] * 1000.0).astype(np.float32)
        if len(xz_pts) >= 3:
            hull = cv2.convexHull(xz_pts)
            if hull is not None and len(hull) >= 3:
                # Taban izini hafifçe içe daraltıp (%96) merkez ofseti ekleyerek aşırı agresif çarpışma önlenir
                hull_xz = (hull.reshape(-1, 2) / 1000.0) * 0.96
                ox, oz = -0.025 * float(dx), -0.025 * float(dz)
                y_col = np.full((len(hull_xz), 1), y_floor, dtype=np.float32)
                self.base_hull_3d = np.column_stack([
                    hull_xz[:, 0] + ox,
                    y_col,
                    hull_xz[:, 1] + oz
                ]).astype(np.float32)

    def _precompute_face_attributes(self):
        """Vektörize çizim için yüzey merkezlerini, birim normalleri ve temel renkleri önceden hesaplar."""
        num_faces = len(self.faces)
        if num_faces == 0 or len(self.vertices) == 0:
            self.face_centroids = np.zeros((0, 3), dtype=np.float32)
            self.face_normals = np.zeros((0, 3), dtype=np.float32)
            self.face_base_colors = np.zeros((0, 3), dtype=np.float32)
            self.face_paintable = np.zeros((0,), dtype=bool)
            self.face_specular = np.zeros((0,), dtype=bool)
            return

        centroids = np.empty((num_faces, 3), dtype=np.float32)
        normals = np.empty((num_faces, 3), dtype=np.float32)
        base_colors = np.empty((num_faces, 3), dtype=np.float32)
        paintable = np.empty((num_faces,), dtype=bool)

        for i, face in enumerate(self.faces):
            pts = self.vertices[face]
            centroids[i] = np.mean(pts, axis=0)

            # İlk 3 köşenin vektörel çarpımıyla yüzey normalini hesapla; dejenere yüzeylerde +Y kullan
            v0, v1, v2 = pts[0], pts[1], pts[2]
            n = np.cross(v1 - v0, v2 - v0)
            norm_len = float(np.linalg.norm(n))
            if norm_len > 1e-6:
                normals[i] = n / norm_len
            else:
                normals[i] = (0.0, 1.0, 0.0)

            # Metal ve cam materyaller boyama dışı bırakılır ve parlaklık (specular) efekti alır
            mat_name = self.face_materials[i]
            base_colors[i] = self.materials.get(mat_name, (180, 180, 180))
            paintable[i] = (not mat_name) or ('metal' not in mat_name.lower() and 'glass' not in mat_name.lower())

        self.face_centroids = centroids
        self.face_normals = normals
        self.face_base_colors = base_colors
        self.face_paintable = paintable
        self.face_specular = ~paintable


def get_cached_model(obj_path):
    """Hızlı kopyalama ve sahneye ekleme için önbellekli OBJModel nesnesini döner."""
    abs_path = os.path.abspath(obj_path)
    if abs_path not in _MODEL_CACHE:
        _MODEL_CACHE[abs_path] = OBJModel(abs_path)
    return _MODEL_CACHE[abs_path]
