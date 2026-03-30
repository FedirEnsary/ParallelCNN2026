import time
import copy
import torch
import torchvision
from torchvision.models import resnet18

model = resnet18()#using resnet18

# runs through current layer and individual compnents of layer if its a BasicBlock or Sequentiok layer
def applyLayer(layer, input):

    #seperates anf runs each convolutions sequentailly, can be later replaced with a parallelized version
    if isinstance(layer, torch.nn.Conv2d):
        individual_outputs = []

        for i in range(layer.out_channels):
            # Create a new Conv2d layer with only 1 out channel
            single_conv = copy.deepcopy(layer)
            single_conv.out_channels = 1

            #coppy relevant weights for this convolution
            single_conv.weight.data = single_conv.weight.data[i:i+1, :, :, :]
            if layer.bias is not None:
                single_conv.bias.data = single_conv.weight.data[i:i+1]

            # Apply specific convolution
            individual_output = single_conv(input)
            individual_outputs.append(individual_output)

        output = torch.cat(individual_outputs, dim=1) # Concatenate along the channel dimension
        return output

    #probably only works for resnet, needs to be rewritten to apply to other models
    elif isinstance(layer, torchvision.models.resnet.BasicBlock):
        out = input
        identity = input
        #loop through all sublayers, apply them
        for name, subLayer in layer.named_children():
            #deal with downsampling seperately
            if isinstance(subLayer, torch.nn.modules.container.Sequential):
                for name, subLayer2 in subLayer.named_children():
                    identity = applyLayer(subLayer2, identity)
            else:
                out = applyLayer(subLayer, out)

        # Add skip connection
        output = out + identity
        return output

    #recursise through all sub layers of a sequential blcok
    elif isinstance(layer, torch.nn.Sequential): 
        output = input
        for _, sub_layer in layer.named_children():
            output = applyLayer(sub_layer, output)
        return output

    #only applies for the final layer, flattens input
    elif isinstance(layer, torch.nn.Linear): 
        input = torch.flatten(input, 1)
        output = layer(input)
        return output

    #all other layer types
    else:
        output = layer(input)
        return output

tick = time.time()
x =20

for i in range(1, x+1):
    test_input = torch.randn(1, 3, 224, 224)#generates a random input tensor of the right proportions for for resnet18
    out = test_input
    for _, layer in model.named_children():
        out = applyLayer(layer, out)

    print("time elapsed for " + str(i) + " evaluations " + str(time.time() - tick))

tick = time.time()
for i in range(1, x+1):
    test_input = torch.randn(1, 3, 224, 224)#generates a random input tensor of the right proportions for for resnet18
    model.eval()
    out = model(test_input)
    print("time elapsed for " + str(i) + " evaluations " + str(time.time() - tick))