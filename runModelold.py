import torch
import torchvision
from torchvision.models import resnet18

model = resnet18()

layersOrder = []
layersDict = {}
for layer, module in model.named_modules():
    print(str(layer))
    print(type(module))
    if isinstance(module, torch.nn.modules.container.Sequential) or isinstance(module, torchvision.models.resnet.BasicBlock):
        continue
        
    if layer == "":
        continue
    layersOrder.append(layer)
    layersDict[layer] = module

test_input = torch.randn(1, 3, 224, 224)
input = test_input

#lastLayer = "exampletextthatdoesn'tappearinalayername"
for layer in layersOrder:
    module = layersDict[layer] #take the corresponding module from layersDict

    #if lastLayer in layer: #skips the internal components of layers for now, evaluating them layer by layer
    #    continue

    print("\nLayer: " + layer + " Input shape: " + str(input.shape))

    if layer == 'fc': #flattens the tensor befor the fully connected layer
        input = torch.flatten(input, 1)

    input = module(input)

    #lastLayer = layer #sets new applied layer as the previous layer

    print("Output shape: " + str(input.shape))

#print(layersOrder)
#print(layers[layersOrder[0]])
# Print model's state_dict
#print(model)
#print("Model's state_dict:")
#for param_tensor in model.state_dict():
#    print(param_tensor, "\t\t", model.state_dict()[param_tensor].size())
