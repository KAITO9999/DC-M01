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
struct Params { uint32_t mode, batch_size, vocab_size, embed_dim, hidden_dim; };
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
    VkMemoryBarrier host_barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    host_barrier.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
    host_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                         1, &host_barrier, 0, nullptr, 0, nullptr);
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
        VkBufferCopy copy{0, 0, static_cast<VkDeviceSize>(params.hidden_dim) * params.batch_size * sizeof(float)};
        vkCmdCopyBuffer(cmd, next.buffer, hidden.buffer, 1, &copy);
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_HOST_BIT, 0,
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
    Buffer weights_buffer, hidden_buffer, next_buffer, output_buffer, token_buffer;
    try {
        if (argc != 6) throw std::runtime_error("usage: vulkan_gru_batch_infer weights.bin shader.spv batch_input.bin max_new_tokens require_hardware_gpu");
        const bool require_hardware_gpu = std::string(argv[5]) == "1";
        std::ifstream f(argv[1], std::ios::binary);
        if (!f) throw std::runtime_error("weights file missing");
        uint32_t header[4]{}; f.read(reinterpret_cast<char*>(header), sizeof(header));
        if (!f || header[0] != 0x44434d31u) throw std::runtime_error("invalid weights header");
        const uint32_t V = header[1], E = header[2], H = header[3];
        const uint32_t max_new = std::max(1u, std::min(128u, static_cast<uint32_t>(std::stoul(argv[4]))));
        std::vector<float> weights(static_cast<size_t>(V) * E + 3ull * H * E + 3ull * H * H + 6ull * H + static_cast<size_t>(V) * H + V);
        f.read(reinterpret_cast<char*>(weights.data()), static_cast<std::streamsize>(weights.size() * sizeof(float)));
        if (!f) throw std::runtime_error("truncated weights file");
        std::ifstream input(argv[3], std::ios::binary);
        if (!input) throw std::runtime_error("batch input file missing");
        uint32_t batch_header[3]{};
        input.read(reinterpret_cast<char*>(batch_header), sizeof(batch_header));
        if (!input || (batch_header[0] != 0x44434231u && batch_header[0] != 0x44434232u))
            throw std::runtime_error("invalid batch input header");
        const bool prefix_patched = batch_header[0] == 0x44434232u;
        const uint32_t B = batch_header[1];
        const uint32_t prefix_width = prefix_patched ? batch_header[2] : 0;
        uint32_t prompt_width = batch_header[2];
        if (prefix_patched) {
            input.read(reinterpret_cast<char*>(&prompt_width), sizeof(prompt_width));
            if (!input) throw std::runtime_error("truncated patched batch header");
        }
        if (B == 0 || B > 128 || prompt_width == 0 || (prefix_patched && prefix_width == 0) ||
            static_cast<uint64_t>(B) * prompt_width + prefix_width > 65536)
            throw std::runtime_error("batch dimensions out of range");
        std::vector<uint32_t> lengths(B), prefix_tokens(prefix_width),
            prompt_tokens(static_cast<size_t>(B) * prompt_width);
        input.read(reinterpret_cast<char*>(lengths.data()), static_cast<std::streamsize>(lengths.size() * sizeof(uint32_t)));
        if (prefix_width)
            input.read(reinterpret_cast<char*>(prefix_tokens.data()), static_cast<std::streamsize>(prefix_tokens.size() * sizeof(uint32_t)));
        input.read(reinterpret_cast<char*>(prompt_tokens.data()), static_cast<std::streamsize>(prompt_tokens.size() * sizeof(uint32_t)));
        if (!input) throw std::runtime_error("truncated batch input");
        for (uint32_t token : prefix_tokens)
            if (token >= V) throw std::runtime_error("shared prefix token out of range");
        for (uint32_t b = 0; b < B; ++b) {
            if ((!prefix_patched && lengths[b] == 0) || lengths[b] > prompt_width)
                throw std::runtime_error("invalid prompt length in batch");
            for (uint32_t t = 0; t < lengths[b]; ++t)
                if (prompt_tokens[static_cast<size_t>(b) * prompt_width + t] >= V)
                    throw std::runtime_error("prompt token out of range");
        }
        std::vector<uint32_t> token_ids(B, 0);
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO}; app.pApplicationName = "DC-M01 Vulkan GRU"; app.apiVersion = VK_API_VERSION_1_1;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ici.pApplicationInfo = &app;
        vkcheck(vkCreateInstance(&ici, nullptr, &instance), "vkCreateInstance");
        uint32_t physical_count = 0; vkcheck(vkEnumeratePhysicalDevices(instance, &physical_count, nullptr), "vkEnumeratePhysicalDevices");
        if (!physical_count) throw std::runtime_error("no Vulkan physical devices");
        std::vector<VkPhysicalDevice> physicals(physical_count);
        vkcheck(vkEnumeratePhysicalDevices(instance, &physical_count, physicals.data()), "vkEnumeratePhysicalDevices");
        VkPhysicalDevice physical = VK_NULL_HANDLE;
        VkPhysicalDeviceProperties properties{};
        uint32_t family = UINT32_MAX;
        // Prefer real integrated/discrete GPUs; only fall back to software/CPU Vulkan
        // when no hardware GPU exposes a compute queue.
        for (uint32_t pass = 0; pass < 2 && physical == VK_NULL_HANDLE; ++pass) {
            for (VkPhysicalDevice candidate : physicals) {
                VkPhysicalDeviceProperties candidate_properties{};
                vkGetPhysicalDeviceProperties(candidate, &candidate_properties);
                const bool hardware_gpu =
                    candidate_properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ||
                    candidate_properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
                if (pass == 0 && !hardware_gpu) continue;
                uint32_t family_count = 0;
                vkGetPhysicalDeviceQueueFamilyProperties(candidate, &family_count, nullptr);
                std::vector<VkQueueFamilyProperties> families(family_count);
                vkGetPhysicalDeviceQueueFamilyProperties(candidate, &family_count, families.data());
                for (uint32_t i = 0; i < family_count; ++i) {
                    if (families[i].queueCount && (families[i].queueFlags & VK_QUEUE_COMPUTE_BIT)) {
                        physical = candidate;
                        properties = candidate_properties;
                        family = i;
                        break;
                    }
                }
                if (physical != VK_NULL_HANDLE) break;
            }
        }
        if (physical == VK_NULL_HANDLE || family == UINT32_MAX)
            throw std::runtime_error("no Vulkan compute queue");
        const bool hardware_gpu =
            properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ||
            properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
        if (require_hardware_gpu && !hardware_gpu)
            throw std::runtime_error("hardware GPU required but only software/CPU Vulkan device is available");
        float priority = 1.0f; VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qci.queueFamilyIndex = family; qci.queueCount = 1; qci.pQueuePriorities = &priority;
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO}; dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
        vkcheck(vkCreateDevice(physical, &dci, nullptr, &device), "vkCreateDevice");
        VkQueue queue = VK_NULL_HANDLE; vkGetDeviceQueue(device, family, 0, &queue);

        weights_buffer = make_buffer(physical, device, weights.size() * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        std::memcpy(weights_buffer.mapped, weights.data(), weights.size() * sizeof(float));
        hidden_buffer = make_buffer(physical, device, static_cast<VkDeviceSize>(H) * B * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        next_buffer = make_buffer(physical, device, static_cast<VkDeviceSize>(H) * B * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        output_buffer = make_buffer(physical, device, static_cast<VkDeviceSize>(std::max(V, H)) * B * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        std::memset(hidden_buffer.mapped, 0, static_cast<size_t>(H) * B * sizeof(float)); std::memset(next_buffer.mapped, 0, static_cast<size_t>(H) * B * sizeof(float));
        token_buffer = make_buffer(physical, device, static_cast<VkDeviceSize>(B) * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        std::memset(token_buffer.mapped, 0, static_cast<size_t>(B) * sizeof(uint32_t));
        VkDescriptorSetLayoutBinding bindings[5]{};
        for (uint32_t i = 0; i < 5; ++i) { bindings[i].binding = i; bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; bindings[i].descriptorCount = 1; bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT; }
        VkDescriptorSetLayoutCreateInfo dlci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO}; dlci.bindingCount = 5; dlci.pBindings = bindings;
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
        VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 5}; VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpci.maxSets = 1; dpci.poolSizeCount = 1; dpci.pPoolSizes = &pool_size;
        vkcheck(vkCreateDescriptorPool(device, &dpci, nullptr, &descriptor_pool), "vkCreateDescriptorPool");
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO}; dsai.descriptorPool = descriptor_pool; dsai.descriptorSetCount = 1; dsai.pSetLayouts = &descriptor_layout;
        VkDescriptorSet descriptor = VK_NULL_HANDLE; vkcheck(vkAllocateDescriptorSets(device, &dsai, &descriptor), "vkAllocateDescriptorSets");
        Buffer* buffers[5] = {&weights_buffer, &hidden_buffer, &next_buffer, &output_buffer, &token_buffer};
        VkDescriptorBufferInfo infos[5]{}; VkWriteDescriptorSet writes[5]{};
        for (uint32_t i = 0; i < 5; ++i) {
            infos[i].buffer = buffers[i]->buffer; infos[i].offset = 0; infos[i].range = buffers[i]->size;
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; writes[i].dstSet = descriptor; writes[i].dstBinding = i;
            writes[i].descriptorCount = 1; writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; writes[i].pBufferInfo = &infos[i];
        }
        vkUpdateDescriptorSets(device, 5, writes, 0, nullptr);
        VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; cpi.queueFamilyIndex = family; cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        vkcheck(vkCreateCommandPool(device, &cpi, nullptr, &command_pool), "vkCreateCommandPool");
        Params params{0, B, V, E, H};
        if (prefix_width) {
            Params prefix_params{0, 1, V, E, H};
            for (uint32_t t = 0; t < prefix_width; ++t) {
                token_ids[0] = prefix_tokens[t];
                std::memcpy(token_buffer.mapped, token_ids.data(), sizeof(uint32_t));
                dispatch(device, queue, command_pool, pipeline, pipeline_layout, descriptor,
                         hidden_buffer, next_buffer, prefix_params, H);
            }
            std::vector<float> shared_hidden(H);
            std::memcpy(shared_hidden.data(), hidden_buffer.mapped, static_cast<size_t>(H) * sizeof(float));
            for (uint32_t b = 1; b < B; ++b)
                std::memcpy(static_cast<float*>(hidden_buffer.mapped) + static_cast<size_t>(b) * H,
                            shared_hidden.data(), static_cast<size_t>(H) * sizeof(float));
        }
        for (uint32_t t = 0; t < prompt_width; ++t) {
            for (uint32_t b = 0; b < B; ++b)
                token_ids[b] = t < lengths[b] ? prompt_tokens[static_cast<size_t>(b) * prompt_width + t] : 0;
            std::memcpy(token_buffer.mapped, token_ids.data(), static_cast<size_t>(B) * sizeof(uint32_t));
            params.mode = 0;
            dispatch(device, queue, command_pool, pipeline, pipeline_layout, descriptor,
                     hidden_buffer, next_buffer, params, H * B);
        }
        std::vector<std::vector<uint32_t>> generated(B);
        std::vector<uint32_t> finished(B, 0);
        uint32_t finished_count = 0;
        for (uint32_t step = 0; step < max_new && finished_count < B; ++step) {
            params.mode = 1;
            dispatch(device, queue, command_pool, pipeline, pipeline_layout, descriptor, hidden_buffer, next_buffer, params, V * B);
            const float* logits = static_cast<const float*>(output_buffer.mapped);
            for (uint32_t b = 0; b < B; ++b) {
                if (finished[b]) { token_ids[b] = 0; continue; }
                const float* row = logits + static_cast<size_t>(b) * V;
                uint32_t best = 0; for (uint32_t i = 1; i < V; ++i) if (row[i] > row[best]) best = i;
                if (best == 1) { finished[b] = 1; ++finished_count; token_ids[b] = 0; }
                else { generated[b].push_back(best); token_ids[b] = best; }
            }
            if (finished_count == B) break;
            std::memcpy(token_buffer.mapped, token_ids.data(), static_cast<size_t>(B) * sizeof(uint32_t));
            params.mode = 0;
            dispatch(device, queue, command_pool, pipeline, pipeline_layout, descriptor, hidden_buffer, next_buffer, params, H * B);
        }
        std::cout << "device=" << properties.deviceName
                  << "\ndevice_type=" << static_cast<uint32_t>(properties.deviceType)
                  << "\nhardware_gpu=" << (hardware_gpu ? 1 : 0)
                  << "\nbatch_count=" << B << "\n";
        for (uint32_t b = 0; b < B; ++b) {
            std::cout << "ids_" << b << "=";
            for (size_t i = 0; i < generated[b].size(); ++i) { if (i) std::cout << ','; std::cout << generated[b][i]; }
            std::cout << "\n";
        }
        std::cout << "status=OK\n";
        vkDeviceWaitIdle(device);
        destroy_buffer(device, output_buffer); destroy_buffer(device, next_buffer); destroy_buffer(device, hidden_buffer); destroy_buffer(device, token_buffer); destroy_buffer(device, weights_buffer);
        vkDestroyCommandPool(device, command_pool, nullptr); vkDestroyDescriptorPool(device, descriptor_pool, nullptr);
        vkDestroyPipeline(device, pipeline, nullptr); vkDestroyShaderModule(device, shader, nullptr);
        vkDestroyPipelineLayout(device, pipeline_layout, nullptr); vkDestroyDescriptorSetLayout(device, descriptor_layout, nullptr);
        vkDestroyDevice(device, nullptr); vkDestroyInstance(instance, nullptr);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "status=ERROR\nerror=" << e.what() << "\n";
        if (device) {
            if (output_buffer.buffer || output_buffer.memory) destroy_buffer(device, output_buffer);
            if (token_buffer.buffer || token_buffer.memory) destroy_buffer(device, token_buffer);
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
