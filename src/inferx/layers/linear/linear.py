import torch
from torch import nn
from inferx.layers.linear.linear_method import LinearMethodBase


class LinearBase(nn.Module):
    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
        params_dtype: torch.dtype | None = None,
        quant_config: None = None,  # todo: 添加 quant config 类型
    ) -> None:
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.has_bias = bias
        self.params_dtype = (
            params_dtype if params_dtype is not None else torch.get_default_dtype()
        )
        self.quant_config = quant_config
        self.quant_method = self.resolve_quant_method(quant_config)

    def resolve_quant_method(self, quant_config: None = None) -> LinearMethodBase:
        if quant_config is None:
            from inferx.layers.linear.linear_method import UnquantLinearMethod

            return UnquantLinearMethod()

        raise NotImplementedError("Quantized linear methods are not supported yet")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class Linear(LinearBase):
    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = True,
        params_dtype: torch.dtype | None = None,
        quant_config: None = None,
    ) -> None:
        super().__init__(input_size, output_size, bias, params_dtype, quant_config)

        self.quant_method.create_weights(
            self, input_size, output_size, params_dtype=self.params_dtype
        )

        self.bias = (
            nn.Parameter(
                torch.empty(output_size, dtype=self.params_dtype), requires_grad=False
            )
            if self.has_bias
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.quant_method.apply(self, x, self.bias)
