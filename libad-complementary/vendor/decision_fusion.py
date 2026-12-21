# Extracted upstream class; see LICENSE.LIBAD and provenance.json.
import numpy as np
from sklearn import linear_model

class DecisionFusionCalibrator:
    def __init__(
        self,
        nu=0.5,
        max_iter=1000,
        random_state=42,
        invert_score=False,
        fit_pixel=True,
        max_pixel_samples=200000,
    ):
        self.nu = nu
        self.max_iter = max_iter
        self.random_state = random_state
        self.invert_score = invert_score
        self.fit_pixel = fit_pixel
        self.max_pixel_samples = max_pixel_samples

        self.image_fuser = linear_model.SGDOneClassSVM(
            random_state=random_state,
            nu=nu,
            max_iter=max_iter,
        )

        self.pixel_fuser = linear_model.SGDOneClassSVM(
            random_state=random_state,
            nu=nu,
            max_iter=max_iter,
        )

        self.image_score_lib = []
        self.pixel_score_lib = []

        self.image_fitted = False
        self.pixel_fitted = False

    def reset(self):
        self.image_score_lib = []
        self.pixel_score_lib = []
        self.image_fitted = False
        self.pixel_fitted = False

    def add_image_scores(self, scores):
        scores = np.asarray(scores, dtype=np.float32)

        if scores.ndim == 1:
            scores = scores.reshape(-1, 1)

        self.image_score_lib.append(scores)

    def add_score_maps(self, score_maps):
        if not self.fit_pixel:
            return

        score_maps = np.asarray(score_maps, dtype=np.float32)

        if score_maps.ndim == 3:
            score_maps = score_maps[:, None, :, :]

        if score_maps.ndim != 4:
            raise ValueError(f"score_maps must be [B, M, H, W] or [B, H, W], got {score_maps.shape}")

        b, m, h, w = score_maps.shape
        pixel_scores = score_maps.transpose(0, 2, 3, 1).reshape(b * h * w, m)

        if self.max_pixel_samples is not None and pixel_scores.shape[0] > self.max_pixel_samples:
            rng = np.random.default_rng(self.random_state)
            idx = rng.choice(
                pixel_scores.shape[0],
                size=self.max_pixel_samples,
                replace=False,
            )
            pixel_scores = pixel_scores[idx]

        self.pixel_score_lib.append(pixel_scores)

    def fit(self):
        if len(self.image_score_lib) == 0:
            raise RuntimeError("No image scores were added to the calibrator.")

        image_scores = np.concatenate(self.image_score_lib, axis=0)

        self.image_fuser.fit(image_scores)
        # 查看拟合出的线性融合参数，供评分方向核查。
        print("OCSVM weights:", self.image_fuser.coef_)
        print("OCSVM offset:", self.image_fuser.offset_)
        print("Invert score:", self.invert_score)

        self.image_fitted = True

        if self.fit_pixel and len(self.pixel_score_lib) > 0:
            pixel_scores = np.concatenate(self.pixel_score_lib, axis=0)

            self.pixel_fuser.fit(pixel_scores)
            self.pixel_fitted = True

        print(f"Image OCSVM fitted with scores: {image_scores.shape}")

        if self.pixel_fitted:
            print("Pixel OCSVM fitted.")

    def transform_image_scores(self, scores):
        if not self.image_fitted:
            raise RuntimeError("Image OCSVM is not fitted.")

        scores = np.asarray(scores, dtype=np.float32)

        if scores.ndim == 1:
            scores = scores.reshape(-1, 1)

        out = self.image_fuser.score_samples(scores)

        if self.invert_score:
            out = -out

        return out.astype(np.float32)

    def transform_score_maps(self, score_maps):
        if not self.pixel_fitted:
            return score_maps

        score_maps = np.asarray(score_maps, dtype=np.float32)

        if score_maps.ndim == 3:
            score_maps = score_maps[:, None, :, :]

        b, m, h, w = score_maps.shape
        pixel_scores = score_maps.transpose(0, 2, 3, 1).reshape(b * h * w, m)

        out = self.pixel_fuser.score_samples(pixel_scores)

        if self.invert_score:
            out = -out

        out = out.reshape(b, h, w)

        return out.astype(np.float32)
