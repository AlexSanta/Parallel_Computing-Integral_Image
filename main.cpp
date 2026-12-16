#include <iostream>
#include <vector>
#include "aos_integral_image.h"
#include "soa_integral_image.h"

int main() {
    const std::string inputFolder = "./Input";
    const std::string outputFolder = "./Output";
    const std::string imgExt = ".jpg";
    const std::vector<std::string> imgNames = {"4K_image", "Full_HD_image", "HD_image"};

    for (const auto &imgName:imgNames)
    {
        aos_test(inputFolder+"/"+imgName+imgExt);
        soa_test(inputFolder+"/"+imgName+imgExt);
    }

    return 0;
}
