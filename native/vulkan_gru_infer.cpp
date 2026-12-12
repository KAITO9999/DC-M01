#include <vulkan/vulkan.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

static void vkcheck(VkResult result, const char* what) {
    if (result != VK_SUCCESS) throw std::runtime_error(std::string(what) + " failed: " + std::to_string(result));
}
struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    void* mapped = nullptr;
};
struct Params { uint32_t mode, token_id, vocab_size, embed_dim, hidden_dim; };
static std::vector<uint32_t> read_spirv(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open SPIR-V file: " + path);
    auto size = f.tellg();
    if (size <= 0 || size % 4 != 0) throw std::runtime_error("invalid SPIR-V file");
    std::vector<uint32_t> data(static_cast<size_t>(size) / 4);
    f.seekg(0); f.read(reinterpret_cast<char*>(data.data()), size);
    return data;
}
static uint32_t memory_type(VkPhysicalDevice physical, uint32_t bits, VkMemoryPropertyFlags flags) {
    VkPhysicalDeviceMemoryProperties props{}; vkGetPhysicalDeviceMemoryProperties(physical, &props);
    for (uint32_t i = 0; i < props.memoryTypeCount; ++i)
        if ((bits & (1u << i)) && (props.memoryTypes[i].propertyFlags & flags) == flags) return i;
    throw std::runtime_error("no compatible Vulkan memory type");
}
static Buffer make_buffer(VkPhysicalDevice physical, VkDevice device, VkDeviceSize size, VkBufferUsageFlags usage) {
    Buffer b; b.size = std::max<VkDeviceSize>(size, 4);
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.size = b.size; info.usage = usage; info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    vkcheck(vkCreateBuffer(device, &info, nullptr, &b.buffer), "vkCreateBuffer");
    VkMemoryRequirements req{}; vkGetBufferMemoryRequirements(device, b.buffer, &req);
    VkMemoryAllocateInfo alloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    alloc.allocationSize = req.size;
    alloc.memoryTypeIndex = memory_type(physical, req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    vkcheck(vkAllocateMemory(device, &alloc, nullptr, &b.memory), "vkAllocateMemory");
    vkcheck(vkBindBufferMemory(device, b.buffer, b.memory, 0), "vkBindBufferMemory");
    vkcheck(vkMapMemory(device, b.memory, 0, b.size, 0, &b.mapped), "vkMapMemory");
    return b;
}
static void destroy_buffer(VkDevice device, Buffer& b) {
    if (b.mapped) vkUnmapMemory(device, b.memory);
    if (b.buffer) vkDestroyBuffer(device, b.buffer, nullptr);
    if (b.memory) vkFreeMemory(device, b.memory, nullptr);
    b = {};
}
static void dispatch(VkDevice device, VkQueue queue, VkCommandPool pool, VkPipeline pipeline,
                     VkPipelineLayout layout, VkDescriptorSet descriptor, Buffer& hidden,
                     Buffer& next, const Params& params, uint32_t count) {
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ai.commandPool = pool; ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; ai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE; vkcheck(vkAllocateCommandBuffers(device, &ai, &cmd), "vkAllocateCommandBuffers");
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkcheck(vkBeginCommandBuffer(cmd, &bi), "vkBeginCommandBuffer");
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &descriptor, 0, nullptr);
    vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Params), &params);
    vkCmdDispatch(cmd, (count + 63) / 64, 1, 1);
    VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    if (params.mode == 0) {
        barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                             1, &barrier, 0, nullptr, 0, nullptr);
        VkBufferCopy copy{0, 0, static_cast<VkDeviceSize>(params.hidden_dim) * sizeof(float)};
        vkCmdCopyBuffer(cmd, next.buffer, hidden.buffer, 1, &copy);
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                             1, &barrier, 0, nullptr, 0, nullptr);
    } else {
        barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0,
                             1, &barrier, 0, nullptr, 0, nullptr);
    }
    vkcheck(vkEndCommandBuffer(cmd), "vkEndCommandBuffer");
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO}; submit.commandBufferCount = 1; submit.pCommandBuffers = &cmd;
    vkcheck(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE), "vkQueueSubmit");
    vkcheck(vkQueueWaitIdle(queue), "vkQueueWaitIdle");
    vkFreeCommandBuffers(device, pool, 1, &cmd);
}
int main(int argc, char** argv) {
    VkInstance instance = VK_NULL_HANDLE; VkDevice device = VK_NULL_HANDLE;
    VkDescriptorSetLayout descriptor_layout = VK_NULL_HANDLE; VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE; VkShaderModule shader = VK_NULL_HANDLE;
    VkDescriptorPool descriptor_pool = VK_NULL_HANDLE; VkCommandPool command_pool = VK_NULL_HANDLE;
    Buffer weights_buffer, hidden_buffer, next_buffer, output_buffer;
    try {
        const bool worker_mode = argc == 4 && std::string(argv[3]) == "--worker";
        if (!worker_mode && argc != 5)
            throw std::runtime_error("usage: vulkan_gru_infer weights.bin shader.spv token_ids max_new_tokens | --worker");
        std::ifstream f(argv[1], std::ios::binary);
        if (!f) throw std::runtime_error("weights file missing");
        uint32_t header[4]{}; f.read(reinterpret_cast<char*>(header), sizeof(header));
        if (!f || header[0] != 0x44434d31u) throw std::runtime_error("invalid weights header");
        const uint32_t V = header[1], E = header[2], H = header[3];
        std::vector<float> weights(static_cast<size_t>(V) * E + 3ull * H * E + 3ull * H * H + 6ull * H + static_cast<size_t>(V) * H + V);
        f.read(reinterpret_cast<char*>(weights.data()), static_cast<std::streamsize>(weights.size() * sizeof(float)));
        if (!f) throw std::runtime_error("truncated weights file");
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO}; app.pApplicationName = "DC-M01 Vulkan GRU"; app.apiVersion = VK_API_VERSION_1_1;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ici.pApplicationInfo = &app;
        vkcheck(vkCreateInstance(&ici, nullptr, &instance), "vkCreateInstance");
        uint32_t physical_count = 0; vkcheck(vkEnumeratePhysicalDevices(instance, &physical_count, nullptr), "vkEnumeratePhysicalDevices");
        if (!physical_count) throw std::runtime_error("no Vulkan physical devices");
        std::vector<VkPhysicalDevice> physicals(physical_count);
        vkcheck(vkEnumeratePhysicalDevices(instance, &physical_count, physicals.data()), "vkEnumeratePhysicalDevices");
        VkPhysicalDevice physical = physicals[0]; VkPhysicalDeviceProperties properties{}; vkGetPhysicalDeviceProperties(physical, &properties);
        uint32_t family_count = 0; vkGetPhysicalDeviceQueueFamilyProperties(physical, &family_count, nullptr);
        std::vector<VkQueueFamilyProperties> families(family_count); vkGetPhysicalDeviceQueueFamilyProperties(physical, &family_count, families.data());
        uint32_t family = UINT32_MAX;
        for (uint32_t i = 0; i < family_count; ++i) if (families[i].queueCount && (families[i].queueFlags & VK_QUEUE_COMPUTE_BIT)) { family = i; break; }
        if (family == UINT32_MAX) throw std::runtime_error("no Vulkan compute queue");
        float priority = 1.0f; VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qci.queueFamilyIndex = family; qci.queueCount = 1; qci.pQueuePriorities = &priority;
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO}; dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
        vkcheck(vkCreateDevice(physical, &dci, nullptr, &device), "vkCreateDevice");
        VkQueue queue = VK_NULL_HANDLE; vkGetDeviceQueue(device, family, 0, &queue);

        weights_buffer = make_buffer(physical, device, weights.size() * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        std::memcpy(weights_buffer.mapped, weights.data(), weights.size() * sizeof(float));
        hidden_buffer = make_buffer(physical, device, H * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        next_buffer = make_buffer(physical, device, H * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        output_buffer = make_buffer(physical, device, std::max(V, H) * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        std::memset(hidden_buffer.mapped, 0, H * sizeof(float)); std::memset(next_buffer.mapped, 0, H * sizeof(float));
        VkDescriptorSetLayoutBinding bindings[4]{};
        for (uint32_t i = 0; i < 4; ++i) { bindings[i].binding = i; bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; bindings[i].descriptorCount = 1; bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT; }
        VkDescriptorSetLayoutCreateInfo dlci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO}; dlci.bindingCount = 4; dlci.pBindings = bindings;
        vkcheck(vkCreateDescriptorSetLayout(device, &dlci, nullptr, &descriptor_layout), "vkCreateDescriptorSetLayout");
        VkPushConstantRange push{}; push.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT; push.size = sizeof(Params);
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO}; plci.setLayoutCount = 1; plci.pSetLayouts = &descriptor_layout; plci.pushConstantRangeCount = 1; plci.pPushConstantRanges = &push;
        vkcheck(vkCreatePipelineLayout(device, &plci, nullptr, &pipeline_layout), "vkCreatePipelineLayout");
        auto spirv = read_spirv(argv[2]); VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smci.codeSize = spirv.size() * sizeof(uint32_t); smci.pCode = spirv.data();
        vkcheck(vkCreateShaderModule(device, &smci, nullptr, &shader), "vkCreateShaderModule");
        VkPipelineShaderStageCreateInfo stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO}; stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; stage.module = shader; stage.pName = "main";
        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO}; cpci.stage = stage; cpci.layout = pipeline_layout;
        vkcheck(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipeline), "vkCreateComputePipelines");
        VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4}; VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpci.maxSets = 1; dpci.poolSizeCount = 1; dpci.pPoolSizes = &pool_size;
        vkcheck(vkCreateDescriptorPool(device, &dpci, nullptr, &descriptor_pool), "vkCreateDescriptorPool");
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO}; dsai.descriptorPool = descriptor_pool; dsai.descriptorSetCount = 1; dsai.pSetLayouts = &descriptor_layout;
        VkDescriptorSet descriptor = VK_NULL_HANDLE; vkcheck(vkAllocateDescriptorSets(device, &dsai, &descriptor), "vkAllocateDescriptorSets");
        Buffer* buffers[4] = {&weights_buffer, &hidden_buffer, &next_buffer, &output_buffer};
        VkDescriptorBufferInfo infos[4]{}; VkWriteDescriptorSet writes[4]{};
        for (uint32_t i = 0; i < 4; ++i) {
            infos[i].buffer = buffers[i]->buffer; infos[i].offset = 0; infos[i].range = buffers[i]->size;
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; writes[i].dstSet = descriptor; writes[i].dstBinding = i;
            writes[i].descriptorCount = 1; writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; writes[i].pBufferInfo = &infos[i];
        }
        vkUpdateDescriptorSets(device, 4, writes, 0, nullptr);
        VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; cpi.queueFamilyIndex = family; cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        vkcheck(vkCreateCommandPool(device, &cpi, nullptr, &command_pool), "vkCreateCommandPool");
        Params params{0, 0, V, E, H};
        auto run_request = [&](const std::string& token_text, uint32_t requested_max_new) {
            std::vector<uint32_t> prompt;
            size_t start = 0;
            while (start < token_text.size()) {
                size_t comma = token_text.find(',', start);
                std::string part = token_text.substr(
                    start, comma == std::string::npos ? std::string::npos : comma - start
                );
                if (!part.empty()) prompt.push_back(static_cast<uint32_t>(std::stoul(part)));
                if (comma == std::string::npos) break;
                start = comma + 1;
            }
            if (prompt.empty()) throw std::runtime_error("empty token sequence");
            const uint32_t max_new = std::max(1u, std::min(128u, requested_max_new));
            std::memset(hidden_buffer.mapped, 0, H * sizeof(float));
            std::memset(next_buffer.mapped, 0, H * sizeof(float));
            for (uint32_t token : prompt) {
                if (token >= V) throw std::runtime_error("prompt token out of range");
                params.mode = 0;
                params.token_id = token;
                dispatch(device, queue, command_pool, pipeline, pipeline_layout,
                         descriptor, hidden_buffer, next_buffer, params, H);
            }
            std::vector<uint32_t> generated;
            for (uint32_t step = 0; step < max_new; ++step) {
                params.mode = 1;
                dispatch(device, queue, command_pool, pipeline, pipeline_layout,
                         descriptor, hidden_buffer, next_buffer, params, V);
                const float* logits = static_cast<const float*>(output_buffer.mapped);
                uint32_t best = 0;
                for (uint32_t i = 1; i < V; ++i)
                    if (logits[i] > logits[best]) best = i;
                if (best == 1) break;
                generated.push_back(best);
                params.mode = 0;
                params.token_id = best;
                dispatch(device, queue, command_pool, pipeline, pipeline_layout,
                         descriptor, hidden_buffer, next_buffer, params, H);
            }
            std::string encoded;
            for (size_t i = 0; i < generated.size(); ++i) {
                if (i) encoded.push_back(',');
                encoded += std::to_string(generated[i]);
            }
            return encoded;
        };

        if (worker_mode) {
            std::cout << "READY\t" << properties.deviceName << std::endl;
            std::string line;
            while (std::getline(std::cin, line)) {
                if (line == "QUIT") {
                    std::cout << "BYE" << std::endl;
                    break;
                }
                const size_t separator = line.find('\t');
                if (separator == std::string::npos) {
                    std::cout << "ERR\tinvalid_request_format" << std::endl;
                    continue;
                }
                try {
                    const auto requested = static_cast<uint32_t>(
                        std::stoul(line.substr(0, separator))
                    );
                    const auto ids = run_request(line.substr(separator + 1), requested);
                    std::cout << "OK\t" << ids << std::endl;
                } catch (const std::exception& error) {
                    std::cout << "ERR\t" << error.what() << std::endl;
                }
            }
        } else {
            const uint32_t max_new = static_cast<uint32_t>(std::stoul(argv[4]));
            const std::string ids = run_request(argv[3], max_new);
            std::cout << "device=" << properties.deviceName << "\nids=" << ids
                      << "\nstatus=OK\n";
        }
        vkDeviceWaitIdle(device);
        destroy_buffer(device, output_buffer); destroy_buffer(device, next_buffer); destroy_buffer(device, hidden_buffer); destroy_buffer(device, weights_buffer);
        vkDestroyCommandPool(device, command_pool, nullptr); vkDestroyDescriptorPool(device, descriptor_pool, nullptr);
        vkDestroyPipeline(device, pipeline, nullptr); vkDestroyShaderModule(device, shader, nullptr);
        vkDestroyPipelineLayout(device, pipeline_layout, nullptr); vkDestroyDescriptorSetLayout(device, descriptor_layout, nullptr);
        vkDestroyDevice(device, nullptr); vkDestroyInstance(instance, nullptr);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "status=ERROR\nerror=" << e.what() << "\n";
        if (device) {
            if (output_buffer.buffer || output_buffer.memory) destroy_buffer(device, output_buffer);
            if (next_buffer.buffer || next_buffer.memory) destroy_buffer(device, next_buffer);
            if (hidden_buffer.buffer || hidden_buffer.memory) destroy_buffer(device, hidden_buffer);
            if (weights_buffer.buffer || weights_buffer.memory) destroy_buffer(device, weights_buffer);
            if (command_pool) vkDestroyCommandPool(device, command_pool, nullptr);
            if (descriptor_pool) vkDestroyDescriptorPool(device, descriptor_pool, nullptr);
            if (pipeline) vkDestroyPipeline(device, pipeline, nullptr);
            if (shader) vkDestroyShaderModule(device, shader, nullptr);
            if (pipeline_layout) vkDestroyPipelineLayout(device, pipeline_layout, nullptr);
            if (descriptor_layout) vkDestroyDescriptorSetLayout(device, descriptor_layout, nullptr);
            vkDestroyDevice(device, nullptr);
        }
        if (instance) vkDestroyInstance(instance, nullptr);
        return 1;
    }
}
