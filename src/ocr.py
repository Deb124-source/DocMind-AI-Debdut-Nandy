
import torch
import torch.nn.functional as F

from .model import CRNN
from .preprocessing import preprocess_image
from .decoder import ctc_greedy_decode


class OCRPredictor:

    def __init__(self, model_path, num_classes=46, device=None):

        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.model = CRNN(
            num_classes=num_classes
        ).to(self.device)

        checkpoint = torch.load(
            model_path,
            map_location=self.device,
            weights_only=False
        )

        self.model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=True
        )

        self.model.eval()

    def predict(self, image_path):

        image_tensor, original_width = preprocess_image(
            image_path
        )

        image_tensor = image_tensor.to(self.device)

        with torch.no_grad():

            outputs = self.model(image_tensor)

            log_probs = F.log_softmax(
                outputs,
                dim=2
            )

            input_length = torch.tensor(
                [outputs.shape[0]],
                dtype=torch.long
            )

            prediction = ctc_greedy_decode(
                log_probs,
                input_length
            )

        return prediction[0]
