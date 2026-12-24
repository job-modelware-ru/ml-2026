FROM waybill-analyzer-ml:stage2

USER root
RUN python -m pip install --no-cache-dir "transformers==5.8.0" \
    && python -m pip check \
    && python -c "import torch; assert torch.__version__ == '2.14.1+cu126' and torch.version.cuda == '12.6'"
USER waybill
