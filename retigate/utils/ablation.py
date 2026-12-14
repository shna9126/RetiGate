import cv2
import numpy as np
from ..core.retina import RetinaCore


class RetinaAblation(RetinaCore):
    """Ablation subclass for systematic component removal studies.

    Variants:
        'baseline'    -- standard golden-baseline behaviour (no ablation)
        'no_dog'      -- removes DoG spatial filtering; uses only centre kernel
        'no_temporal' -- removes leaky integration; state = m_bipolar each frame
        'no_global'   -- removes global inhibition; local suppression only

    (The former 'no_sac' variant is retired in v2.0 with the SAC stage; the
    directional-selectivity ablation now lives in
    ``retigate.variants.sac_gate.SACGateVariant`` and is compared against
    the shipped 4-stage core in Table 8.)
    """

    VARIANTS = ('baseline', 'no_dog', 'no_temporal', 'no_global')

    def __init__(self, variant: str = 'baseline'):
        if variant not in self.VARIANTS:
            raise ValueError(f"variant must be one of {self.VARIANTS}, got '{variant}'")
        super().__init__(
            amacrine_decay=0.1,
            global_weight=1.5,
            threshold=0.10,
            use_global_inh=True,
        )
        self.variant = variant

    def process_frame(self, frame: np.ndarray) -> dict:
        img = frame.astype(np.float32) / 255.0

        # --- Stage 1: Spatial filtering ---
        if self.variant == 'no_dog':
            m_bipolar = cv2.sepFilter2D(img, -1, self.m_center_k1d, self.m_center_k1d,
                                        borderType=cv2.BORDER_REFLECT)
        else:
            m_c = cv2.sepFilter2D(img, -1, self.m_center_k1d, self.m_center_k1d,
                                  borderType=cv2.BORDER_REFLECT)
            m_s = cv2.sepFilter2D(img, -1, self.m_surround_k1d, self.m_surround_k1d,
                                  borderType=cv2.BORDER_REFLECT)
            m_bipolar = np.abs(m_c - m_s)

        # --- Stage 2: Temporal integration ---
        if self.variant == 'no_temporal':
            local_memory = m_bipolar
        else:
            if self.amacrine_state is None:
                self.amacrine_state = np.zeros_like(m_bipolar)
            self.amacrine_state = (
                self.amacrine_decay * m_bipolar +
                (1 - self.amacrine_decay) * self.amacrine_state
            )
            local_memory = self.amacrine_state

        # --- Stage 3: Inhibition ---
        if self.variant == 'no_global':
            inhibition = local_memory
        else:
            inhibition = local_memory + self.global_weight * np.mean(local_memory)

        m_ganglion = np.maximum(0.0, m_bipolar - inhibition)

        active_mask = m_ganglion > self.threshold
        sparsity = 1.0 - (np.sum(active_mask) / active_mask.size)

        return {
            'M_Motion': m_ganglion,
            'sparsity': float(sparsity),
            'active_mask': active_mask,
        }
