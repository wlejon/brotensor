#include "api.h"
#include "api_internal.h"

#include <filesystem>
#include <functional>
#include <memory>
#include <string>

namespace brotensor::api {

namespace {

namespace ev = bronze::embed;

std::function<std::string(const std::string&)>& pathResolverSlot() {
    static std::function<std::string(const std::string&)> resolver;
    return resolver;
}

} // namespace

std::string resolvePath(const std::string& path) {
    auto& r = pathResolverSlot();
    return r ? r(path) : path;
}

void setPathResolver(std::function<std::string(const std::string&)> resolver) {
    pathResolverSlot() = std::move(resolver);
}

std::string gatedPath(const char* path, bool write) {
    std::string resolved = resolvePath(path ? path : "");
    if (!ev::accessGateActive()) return resolved;
    namespace fs = std::filesystem;
    fs::path p(std::u8string(resolved.begin(), resolved.end()));
    std::error_code ec;
    fs::path abs = fs::absolute(p, ec);
    if (ec) abs = p;
    const std::u8string u8 = abs.lexically_normal().u8string();
    std::string subject(u8.begin(), u8.end());
    if (std::string refused = ev::checkAccess(write ? ev::AccessKind::Write : ev::AccessKind::Read, subject);
        !refused.empty()) {
        ev::throwAccessError(refused, "EACCES", subject);
    }
    return resolved;
}

bool registerTensorNatives(std::string* error) {
    (void)error;
    return true;
}

void installTensorJS() {
    installTensor();
}

void installTensor() {
    ev::Persistent global(ev::getRealmGlobal());
    if (!ev::isObject(global.get())) return;

    ev::Persistent bro(ev::getProperty(global.get(), "bro"));
    if (!ev::isObject(bro.get())) {
        ev::GlobalValue bg = ev::globalValue("bro");
        if (bg.found && ev::isObject(bg.value)) {
            bro.set(bg.value);
        } else {
            bro.set(ev::createObject());
            ev::registerGlobal("bro", bro.get());
        }
        global.set(ev::setProperty(global.get(), "bro", bro.get()));
    }

    ev::Persistent ns(ev::getProperty(bro.get(), "tensor"));
    if (!ev::isObject(ns.get())) {
        ns.set(ev::createObject());
        bro.set(ev::setProperty(bro.get(), "tensor", ns.get()));
    }

    // Core must run first so g_gpuTensorClass is installed in the current realm.
    installTensorCore(ns.get());
    installTensorOps(ns.get());
    installTensorNn(ns.get());
    installTensorAttention(ns.get());
    installTensorSafetensors(ns.get());
    installTensorBatched(ns.get());
    installTensorAttn2(ns.get());
    installTensorAudio(ns.get());
    installTensorAudioB(ns.get());
    installTensorConv(ns.get());
    installTensorInt8(ns.get());
    installTensorMisc(ns.get());
    installTensorExtra(ns.get());
    installTensorExtraNn(ns.get());
    installTensorExtraConv(ns.get());
    installTensorGguf(ns.get());
    installTensorOpsExt(ns.get());
}

brotensor::Tensor* getTensorFromHandle(bronze::Value val) {
    auto* h = toHandle(val);
    return h ? &h->tensor : nullptr;
}

bronze::Value createGpuTensorValue(brotensor::Tensor tensor) {
    return g_gpuTensorClass.createInstance(
        std::make_unique<GpuTensorHandle>(std::move(tensor)));
}

bronze::Value createGpuTensorValueWithOwner(brotensor::Tensor tensor, std::shared_ptr<void> owner) {
    return g_gpuTensorClass.createInstance(
        std::make_unique<GpuTensorHandle>(std::move(tensor), std::vector<int64_t>{}, std::move(owner)));
}

bool isGpuTensorValue(bronze::Value val) {
    return static_cast<GpuTensorHandle*>(g_gpuTensorClass.unwrap(val)) != nullptr;
}

bool takeTensorFromHandle(bronze::Value val, TransferredTensor& out, std::string* err) {
    auto* h = static_cast<GpuTensorHandle*>(g_gpuTensorClass.unwrap(val));
    if (!h) {
        if (err) *err = "value is not a GpuTensor";
        return false;
    }
    if (h->disposed) {
        if (err) *err = "GpuTensor is disposed";
        return false;
    }
    if (h->tensor.data && h->tensor.device.is_gpu()) {
        brotensor::sync(h->tensor.device);
    }
    out.tensor = std::move(h->tensor);
    out.shape = std::move(h->shape);
    out.owner = std::move(h->external_owner);
    h->tensor = brotensor::Tensor{};
    h->shape.clear();
    h->external_owner.reset();
    h->disposed = true;
    return true;
}

bronze::Value createGpuTensorFromTransferred(TransferredTensor&& transferred) {
    return g_gpuTensorClass.createInstance(
        std::make_unique<GpuTensorHandle>(std::move(transferred.tensor),
                                          std::move(transferred.shape),
                                          std::move(transferred.owner)));
}

} // namespace brotensor::api
