# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
from vllm.model_executor.layers.layernorm import GemmaRMSNorm, RMSNorm, RMSNormGated
from vllm_metax.ops.c550_decode_ops import try_rmsnorm_bf16


@RMSNorm.register_oot
class MacaRMSNorm(RMSNorm):
    def forward_oot(self, x, residual=None):
        if self.variance_size_override is None and self.has_weight:
            out = try_rmsnorm_bf16(x, self.weight, self.variance_epsilon, residual)
            if out is not None:
                return out
        return self.forward_cuda(x, residual)


@GemmaRMSNorm.register_oot
class MacaGemmaRMSNorm(GemmaRMSNorm):
    def forward_oot(self, *args, **kwargs):
        return self.forward_cuda(*args, **kwargs)


@RMSNormGated.register_oot
class MacaRMSNormGated(RMSNormGated):
    def forward_oot(self, *args, **kwargs):
        return self.forward_cuda(*args, **kwargs)
