/*
 * Copyright (C) Advanced Micro Devices, Inc. 2026. ALL RIGHTS RESERVED.
 * See file LICENSE for terms.
 */

#ifdef HAVE_CONFIG_H
#  include "config.h"
#endif

#include "rocm_base.h"

#include <uct/rocm/ipc/rocm_ipc_iface.h>
#include <ucs/datastruct/pgtable.h>
#include <ucs/datastruct/list.h>
#include <ucs/type/spinlock.h>
#include <ucs/type/status.h>
#include <ucs/debug/log.h>
#include <ucs/sys/math.h>
#include <ucs/sys/sys.h>
#include <ucm/api/ucm.h>
#include <unistd.h>

#ifdef HAVE_ROCM_VMM_TYPE
/*
 * VMM mapping registry.
 *
 * Older ROCr reports agentBaseAddress in hsa_amd_pointer_info() as the queried
 * pointer (not the hsa_amd_vmem_map() base) for VMEM memory, and no other HSA
 * API resolves an interior VMM pointer to its mapping base. The base is
 * observable only at vmem_map() time, so this registry records every rocm
 * mapping reported by the ucm mem-type hooks (and the existing-allocation
 * replay) and lets the IPC and mem_query paths recover the exact base for a VMM
 * pointer. It is independent of the memtype cache, so it works with
 * UCX_MEMTYPE_CACHE=n.
 *
 * Unlike the memtype cache it never merges adjacent regions: each vmem_map() is
 * a distinct allocation whose base is the exact key required by
 * hsa_amd_vmem_retain_alloc_handle(), and merging would return a neighbouring
 * mapping's base; adjacency also lets the IPC path flag pool chunks (is_pooled).
 *
 * Without the registry, the functions below query ROCr directly and use its
 * mapping base only if an init-time probe shows that ROCr reports it.
 */
typedef struct uct_rocm_base_vmm_region {
    ucs_pgt_region_t super;  /**< page-aligned [start, end) for the page table */
    ucs_list_link_t  list;   /**< used to collect regions for removal */
    void             *base;  /**< exact allocation base */
    size_t           size;   /**< exact allocation size */
    uint64_t         reg_id; /**< stable id for this live mapping */
    int              granted;/**< GPU access granted once on first use */
} uct_rocm_base_vmm_region_t;

/* Monotonic id assigned once per live mapping (under the registry lock). Gives
 * the rocm_ipc rkey a stable identity for the same live chunk, so concurrent
 * re-registrations hit the IPC cache instead of unmapping each other. */
static uint64_t uct_rocm_base_vmm_reg_id = 0;

static struct {
    ucs_spinlock_t lock;
    ucs_pgtable_t  pgtable;
    int            initialized;
} uct_rocm_base_vmm_registry;

/* Non-zero if ROCr reports the vmem_map() base/size of interior pointers. */
static int uct_rocm_base_vmm_rocr_base = 0;

static ucs_pgt_dir_t *
uct_rocm_base_vmm_pgt_dir_alloc(const ucs_pgtable_t *pgtable)
{
    void *ptr;
    int ret;

    ret = ucs_posix_memalign(&ptr,
                             ucs_max(sizeof(void*), UCS_PGT_ENTRY_MIN_ALIGN),
                             sizeof(ucs_pgt_dir_t), "rocm_vmm_pgdir");

    return (ret == 0) ? ptr : NULL;
}

static void uct_rocm_base_vmm_pgt_dir_release(const ucs_pgtable_t *pgtable,
                                              ucs_pgt_dir_t *dir)
{
    ucs_free(dir);
}

static void uct_rocm_base_vmm_region_collect(const ucs_pgtable_t *pgtable,
                                             ucs_pgt_region_t *pgt_region,
                                             void *arg)
{
    uct_rocm_base_vmm_region_t *region =
            ucs_derived_of(pgt_region, uct_rocm_base_vmm_region_t);

    ucs_list_add_tail((ucs_list_link_t*)arg, &region->list);
}

/* registry lock must be held */
static void uct_rocm_base_vmm_registry_remove(ucs_pgt_addr_t start,
                                              ucs_pgt_addr_t end)
{
    uct_rocm_base_vmm_region_t *region, *tmp;
    UCS_LIST_HEAD(region_list);

    ucs_pgtable_search_range(&uct_rocm_base_vmm_registry.pgtable, start, end - 1,
                             uct_rocm_base_vmm_region_collect, &region_list);
    ucs_list_for_each_safe(region, tmp, &region_list, list) {
        ucs_pgtable_remove(&uct_rocm_base_vmm_registry.pgtable, &region->super);
        ucs_free(region);
    }
}

/* registry lock must be held */
static void uct_rocm_base_vmm_registry_insert(void *address, size_t size)
{
    ucs_pgt_addr_t start = ucs_align_down_pow2((uintptr_t)address,
                                               UCS_PGT_ADDR_ALIGN);
    ucs_pgt_addr_t end   = ucs_align_up_pow2((uintptr_t)address + size,
                                             UCS_PGT_ADDR_ALIGN);
    uct_rocm_base_vmm_region_t *region;
    ucs_status_t status;
    int ret;

    if (start >= end) {
        return;
    }

    /* replace (never merge) any region overlapping the new range */
    uct_rocm_base_vmm_registry_remove(start, end);

    ret = ucs_posix_memalign((void**)&region,
                             ucs_max(sizeof(void*), UCS_PGT_ENTRY_MIN_ALIGN),
                             sizeof(*region), "rocm_vmm_region");
    if (ret != 0) {
        ucs_warn("failed to allocate rocm vmm region");
        return;
    }

    region->super.start = start;
    region->super.end   = end;
    region->base        = address;
    region->size        = size;
    region->reg_id      = ++uct_rocm_base_vmm_reg_id;
    region->granted     = 0;

    status = ucs_pgtable_insert(&uct_rocm_base_vmm_registry.pgtable,
                                &region->super);
    if (status != UCS_OK) {
        ucs_warn("failed to insert rocm vmm region [0x%lx..0x%lx]: %s", start,
                 end, ucs_status_string(status));
        ucs_free(region);
    }
}

/* Grant RW access to VMM mapping [va, va+size) for the local GPU agents that
 * lack it. */
static hsa_status_t uct_rocm_base_vmm_set_gpu_access(void *va, size_t size);

static void uct_rocm_base_vmm_event_cb(ucm_event_type_t event_type,
                                       ucm_event_t *event, void *arg)
{
    void *address = event->mem_type.address;
    size_t size   = event->mem_type.size;
    hsa_amd_pointer_type_t hsa_mem_type;
    hsa_status_t status;

    if (size == 0) {
        return;
    }

    if (event_type & UCM_EVENT_MEM_TYPE_ALLOC) {
        status = uct_rocm_base_get_ptr_info(address, size, NULL, NULL,
                                            &hsa_mem_type, NULL, NULL);
        if ((status != HSA_STATUS_SUCCESS) ||
            (hsa_mem_type != HSA_EXT_POINTER_TYPE_HSA_VMEM)) {
            return;
        }

        /* Record the mapping only; access is granted lazily on first use. */
        ucs_spin_lock(&uct_rocm_base_vmm_registry.lock);
        uct_rocm_base_vmm_registry_insert(address, size);
        ucs_spin_unlock(&uct_rocm_base_vmm_registry.lock);
    } else if (event_type & UCM_EVENT_MEM_TYPE_FREE) {
        /* Remove by range; harmless if the range was never a VMM mapping. */
        ucs_spin_lock(&uct_rocm_base_vmm_registry.lock);
        uct_rocm_base_vmm_registry_remove(
                ucs_align_down_pow2((uintptr_t)address, UCS_PGT_ADDR_ALIGN),
                ucs_align_up_pow2((uintptr_t)address + size,
                                  UCS_PGT_ADDR_ALIGN));
        ucs_spin_unlock(&uct_rocm_base_vmm_registry.lock);
    }
}

/* Non-zero if ROCr reports @a ptr inside a VMM mapping; fills @a info. */
static int uct_rocm_base_vmm_ptr_info(const void *ptr,
                                      hsa_amd_pointer_info_t *info)
{
    info->size = sizeof(*info);
    return (hsa_amd_pointer_info(ptr, info, NULL, NULL, NULL) ==
            HSA_STATUS_SUCCESS) &&
           (info->type == HSA_EXT_POINTER_TYPE_HSA_VMEM);
}

static int uct_rocm_base_vmm_is_mapped(const void *ptr)
{
    hsa_amd_pointer_info_t info;

    return uct_rocm_base_vmm_ptr_info(ptr, &info);
}

/* Map two granules and check what ROCr reports for the second one. */
static int uct_rocm_base_vmm_probe_base(void)
{
    hsa_amd_memory_pool_t pool = {0};
    int found                  = 0;
    hsa_amd_vmem_alloc_handle_t handle;
    hsa_amd_pointer_info_t info;
    size_t granule, size;
    void *va;

    if ((uct_rocm_base_get_last_device_pool(&pool) != UCS_OK) ||
        (pool.handle == 0) ||
        (hsa_amd_memory_pool_get_info(
                 pool, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_GRANULE,
                 &granule) != HSA_STATUS_SUCCESS)) {
        return 0;
    }

    size = 2 * granule;
    if (hsa_amd_vmem_address_reserve(&va, size, 0, 0) != HSA_STATUS_SUCCESS) {
        return 0;
    }

    if (hsa_amd_vmem_handle_create(pool, size, MEMORY_TYPE_NONE, 0, &handle) !=
        HSA_STATUS_SUCCESS) {
        goto out_free_va;
    }

    if (hsa_amd_vmem_map(va, size, 0, handle, 0) != HSA_STATUS_SUCCESS) {
        goto out_release_handle;
    }

    found = uct_rocm_base_vmm_ptr_info(UCS_PTR_BYTE_OFFSET(va, granule),
                                       &info) &&
            (info.agentBaseAddress == va) && (info.sizeInBytes == size);
    hsa_amd_vmem_unmap(va, size);
out_release_handle:
    hsa_amd_vmem_handle_release(handle);
out_free_va:
    hsa_amd_vmem_address_free(va, size);
    return found;
}

static void uct_rocm_base_vmm_registry_init(void)
{
    ucs_status_t status;

    if (ucs_spinlock_init(&uct_rocm_base_vmm_registry.lock, 0) != UCS_OK) {
        ucs_warn("failed to init rocm vmm registry lock");
        return;
    }

    status = ucs_pgtable_init(&uct_rocm_base_vmm_registry.pgtable,
                              uct_rocm_base_vmm_pgt_dir_alloc,
                              uct_rocm_base_vmm_pgt_dir_release);
    if (status != UCS_OK) {
        ucs_warn("failed to init rocm vmm pgtable: %s",
                 ucs_status_string(status));
        ucs_spinlock_destroy(&uct_rocm_base_vmm_registry.lock);
        return;
    }

    /* EXISTING_ALLOC replays mappings created before the handler was
     * installed, which closes most of the pre-hook gap for VMM bases. */
    status = ucm_set_event_handler(UCM_EVENT_MEM_TYPE_ALLOC |
                                           UCM_EVENT_MEM_TYPE_FREE |
                                           UCM_EVENT_FLAG_EXISTING_ALLOC,
                                   1000, uct_rocm_base_vmm_event_cb, NULL);
    if (status != UCS_OK) {
        ucs_diag("failed to set rocm vmm event handler: %s",
                 ucs_status_string(status));
        ucs_pgtable_cleanup(&uct_rocm_base_vmm_registry.pgtable);
        ucs_spinlock_destroy(&uct_rocm_base_vmm_registry.lock);
        return;
    }

    uct_rocm_base_vmm_registry.initialized = 1;
}

void uct_rocm_base_vmm_init(void)
{
    ucs_on_off_auto_value_t mode = uct_rocm_ipc_vmm_registry_mode();

    uct_rocm_base_vmm_rocr_base = uct_rocm_base_vmm_probe_base();
    if ((mode == UCS_CONFIG_ON) ||
        ((mode == UCS_CONFIG_AUTO) && !uct_rocm_base_vmm_rocr_base)) {
        uct_rocm_base_vmm_registry_init();
    } else if (!uct_rocm_base_vmm_rocr_base) {
        ucs_diag("ROCr does not report VMM mapping bases, so with "
                 "UCX_ROCM_IPC_VMM_REGISTRY=off VMM buffers are staged "
                 "instead of using rocm_ipc or dmabuf");
    }

    ucs_debug("rocm vmm registry is %s, ROCr %s vmm mapping bases",
              uct_rocm_base_vmm_registry.initialized ? "active" : "inactive",
              uct_rocm_base_vmm_rocr_base ? "reports" : "does not report");
}

/* Symmetric teardown for uct_rocm_base_vmm_init: unhook the event handler
 * before the module unloads, then free all regions and the pgtable. */
void uct_rocm_base_vmm_cleanup(void)
{
    uct_rocm_base_vmm_region_t *region, *tmp;
    UCS_LIST_HEAD(region_list);

    if (!uct_rocm_base_vmm_registry.initialized) {
        return;
    }

    ucm_unset_event_handler(UCM_EVENT_MEM_TYPE_ALLOC | UCM_EVENT_MEM_TYPE_FREE,
                            uct_rocm_base_vmm_event_cb, NULL);

    ucs_pgtable_purge(&uct_rocm_base_vmm_registry.pgtable,
                      uct_rocm_base_vmm_region_collect, &region_list);
    ucs_list_for_each_safe(region, tmp, &region_list, list) {
        ucs_free(region);
    }

    ucs_pgtable_cleanup(&uct_rocm_base_vmm_registry.pgtable);
    ucs_spinlock_destroy(&uct_rocm_base_vmm_registry.lock);
    uct_rocm_base_vmm_registry.initialized = 0;
}

static ucs_status_t
uct_rocm_base_vmm_rocr_lookup(const void *ptr, void **base, size_t *size)
{
    hsa_amd_pointer_info_t info;

    if (!uct_rocm_base_vmm_rocr_base ||
        !uct_rocm_base_vmm_ptr_info(ptr, &info)) {
        return UCS_ERR_NO_ELEM;
    }

    *base = info.agentBaseAddress;
    *size = info.sizeInBytes;
    return UCS_OK;
}

ucs_status_t uct_rocm_base_vmm_lookup_base(const void *ptr, void **base,
                                           size_t *size, uint64_t *reg_id)
{
    ucs_pgt_region_t *pgt_region;
    uct_rocm_base_vmm_region_t *region;
    ucs_status_t status = UCS_ERR_NO_ELEM;

    if (!uct_rocm_base_vmm_registry.initialized) {
        status = uct_rocm_base_vmm_rocr_lookup(ptr, base, size);
        if ((status == UCS_OK) && (reg_id != NULL)) {
            *reg_id = 0;
        }
        return status;
    }

    ucs_spin_lock(&uct_rocm_base_vmm_registry.lock);
    pgt_region = ucs_pgtable_lookup(&uct_rocm_base_vmm_registry.pgtable,
                                    (ucs_pgt_addr_t)(uintptr_t)ptr);
    if (pgt_region != NULL) {
        region = ucs_derived_of(pgt_region, uct_rocm_base_vmm_region_t);
        *base  = region->base;
        *size  = region->size;
        if (reg_id != NULL) {
            *reg_id = region->reg_id;
        }
        status = UCS_OK;
    }
    ucs_spin_unlock(&uct_rocm_base_vmm_registry.lock);
    return status;
}

/* Non-zero if [base, base+size) abuts another VMM mapping -- the signal the IPC
 * path uses to treat it as a pool chunk (e.g. hipMallocAsync) and stage it. */
int uct_rocm_base_vmm_is_pooled(const void *base, size_t size)
{
    uintptr_t start = (uintptr_t)base;
    uintptr_t end   = start + size;
    int pooled;

    if (!uct_rocm_base_vmm_registry.initialized) {
        return uct_rocm_base_vmm_is_mapped((void*)end) ||
               ((start > 0) && uct_rocm_base_vmm_is_mapped((void*)(start - 1)));
    }

    ucs_spin_lock(&uct_rocm_base_vmm_registry.lock);
    pooled = (ucs_pgtable_lookup(&uct_rocm_base_vmm_registry.pgtable,
                                 (ucs_pgt_addr_t)end) != NULL) ||
             ((start > 0) &&
              (ucs_pgtable_lookup(&uct_rocm_base_vmm_registry.pgtable,
                                  (ucs_pgt_addr_t)(start - 1)) != NULL));
    ucs_spin_unlock(&uct_rocm_base_vmm_registry.lock);
    return pooled;
}

static void uct_rocm_base_vmm_found_cb(const ucs_pgtable_t *pgtable,
                                       ucs_pgt_region_t *pgt_region, void *arg)
{
    *(int*)arg = 1;
}

int uct_rocm_base_vmm_range_overlaps(const void *addr, size_t length)
{
    ucs_pgt_addr_t start = ucs_align_down_pow2((uintptr_t)addr, UCS_PGT_ADDR_ALIGN);
    ucs_pgt_addr_t end   = ucs_align_up_pow2((uintptr_t)addr + length,
                                             UCS_PGT_ADDR_ALIGN);
    int found            = 0;

    if (!uct_rocm_base_vmm_registry.initialized) {
        /* ROCr answers per address, so check both ends of the range. */
        return (length > 0) &&
               (uct_rocm_base_vmm_is_mapped(addr) ||
                uct_rocm_base_vmm_is_mapped(
                        UCS_PTR_BYTE_OFFSET(addr, length - 1)));
    }

    if (start >= end) {
        return 0;
    }

    ucs_spin_lock(&uct_rocm_base_vmm_registry.lock);
    ucs_pgtable_search_range(&uct_rocm_base_vmm_registry.pgtable, start, end - 1,
                             uct_rocm_base_vmm_found_cb, &found);
    ucs_spin_unlock(&uct_rocm_base_vmm_registry.lock);
    return found;
}

/* Grant RW access to all local GPU agents for the mapping holding @a ptr, once
 * per mapping. Called from the copy path on first use, so unused mappings
 * recorded by the mem-type hook are never touched. */
ucs_status_t uct_rocm_base_vmm_ensure_access(const void *ptr)
{
    uct_rocm_base_vmm_region_t *region;
    ucs_pgt_region_t *pgt_region;
    void *base  = NULL;
    size_t size = 0;

    if (!uct_rocm_base_vmm_registry.initialized) {
        /* No grant-once state; agents that already have access are skipped. */
        if ((uct_rocm_base_vmm_rocr_lookup(ptr, &base, &size) == UCS_OK) &&
            (uct_rocm_base_vmm_set_gpu_access(base, size) !=
             HSA_STATUS_SUCCESS)) {
            ucs_debug("failed to grant GPU access to vmm mapping %p", base);
            return UCS_ERR_IO_ERROR;
        }

        return UCS_OK; /* granted, or base unknown like an untracked mapping */
    }

    ucs_spin_lock(&uct_rocm_base_vmm_registry.lock);
    pgt_region = ucs_pgtable_lookup(&uct_rocm_base_vmm_registry.pgtable,
                                    (ucs_pgt_addr_t)(uintptr_t)ptr);
    if (pgt_region != NULL) {
        region = ucs_derived_of(pgt_region, uct_rocm_base_vmm_region_t);
        if (!region->granted) {
            base = region->base;
            size = region->size;
        }
    }
    ucs_spin_unlock(&uct_rocm_base_vmm_registry.lock);

    if (base == NULL) {
        return UCS_OK; /* untracked, or already granted */
    }

    if (uct_rocm_base_vmm_set_gpu_access(base, size) != HSA_STATUS_SUCCESS) {
        ucs_debug("failed to grant GPU access to vmm mapping %p", base);
        return UCS_ERR_IO_ERROR;
    }

    ucs_spin_lock(&uct_rocm_base_vmm_registry.lock);
    pgt_region = ucs_pgtable_lookup(&uct_rocm_base_vmm_registry.pgtable,
                                    (ucs_pgt_addr_t)(uintptr_t)ptr);
    if (pgt_region != NULL) {
        ucs_derived_of(pgt_region, uct_rocm_base_vmm_region_t)->granted = 1;
    }
    ucs_spin_unlock(&uct_rocm_base_vmm_registry.lock);
    return UCS_OK;
}

static hsa_status_t uct_rocm_base_vmm_set_gpu_access(void *va, size_t size)
{
    int num_descs = 0;
    hsa_amd_memory_access_desc_t *descs;
    hsa_access_permission_t perms;
    hsa_agent_t *gpu_agents;
    int num_gpu, i;

    num_gpu = uct_rocm_base_get_gpu_agents(&gpu_agents);
    if (num_gpu == 0) {
        return HSA_STATUS_SUCCESS;
    }

    /* Agents left out keep their access, so their in-flight copies are not
     * disturbed. */
    descs = ucs_alloca(num_gpu * sizeof(*descs));
    for (i = 0; i < num_gpu; i++) {
        if ((hsa_amd_vmem_get_access(va, &perms, gpu_agents[i]) ==
             HSA_STATUS_SUCCESS) &&
            (perms == HSA_ACCESS_PERMISSION_RW)) {
            continue;
        }

        descs[num_descs].permissions  = HSA_ACCESS_PERMISSION_RW;
        descs[num_descs].agent_handle = gpu_agents[i];
        ++num_descs;
    }

    if (num_descs == 0) {
        return HSA_STATUS_SUCCESS;
    }

    return hsa_amd_vmem_set_access(va, size, descs, num_descs);
}

ucs_status_t uct_rocm_base_vmm_export_fd(void *base, int *fd_p)
{
    hsa_amd_vmem_alloc_handle_t vmem_handle;
    hsa_status_t status;

    status = hsa_amd_vmem_retain_alloc_handle(&vmem_handle, base);
    if (status != HSA_STATUS_SUCCESS) {
        ucs_error("hsa_amd_vmem_retain_alloc_handle(%p) failed: %d", base,
                  status);
        return UCS_ERR_INVALID_ADDR;
    }

    status = hsa_amd_vmem_export_shareable_handle(fd_p, vmem_handle, 0);
    hsa_amd_vmem_handle_release(vmem_handle);
    if (status != HSA_STATUS_SUCCESS) {
        ucs_error("hsa_amd_vmem_export_shareable_handle(%p) failed: %d", base,
                  status);
        return UCS_ERR_INVALID_ADDR;
    }

    return UCS_OK;
}

/* Imports @a fd (consumed and closed here), reserves and maps a VA range, and
 * grants RW access to all local GPU agents so any copy engine can use it. */
ucs_status_t uct_rocm_base_vmm_import_map(int fd, size_t length, void **va_p)
{
    hsa_amd_vmem_alloc_handle_t vmem_handle;
    hsa_status_t status;
    void *va = NULL;

    status = hsa_amd_vmem_import_shareable_handle(fd, &vmem_handle);
    close(fd);
    if (status != HSA_STATUS_SUCCESS) {
        ucs_error("hsa_amd_vmem_import_shareable_handle failed: %d", status);
        return UCS_ERR_INVALID_ADDR;
    }

    status = hsa_amd_vmem_address_reserve(&va, length, 0, 0);
    if (status != HSA_STATUS_SUCCESS) {
        goto err_release;
    }

    status = hsa_amd_vmem_map(va, length, 0, vmem_handle, 0);
    if (status != HSA_STATUS_SUCCESS) {
        goto err_free_va;
    }

    status = uct_rocm_base_vmm_set_gpu_access(va, length);
    if (status != HSA_STATUS_SUCCESS) {
        hsa_amd_vmem_unmap(va, length);
        goto err_free_va;
    }

    hsa_amd_vmem_handle_release(vmem_handle);
    *va_p = va;
    return UCS_OK;

err_free_va:
    hsa_amd_vmem_address_free(va, length);
err_release:
    hsa_amd_vmem_handle_release(vmem_handle);
    return UCS_ERR_INVALID_ADDR;
}

void uct_rocm_base_vmm_unmap(void *va, size_t length)
{
    if (hsa_amd_vmem_unmap(va, length) != HSA_STATUS_SUCCESS) {
        ucs_warn("failed to vmem_unmap addr:%p", va);
    }
    if (hsa_amd_vmem_address_free(va, length) != HSA_STATUS_SUCCESS) {
        ucs_warn("failed to free vmm addr:%p", va);
    }
}
#else
/* VMM-less build: the registry and dmabuf export/import are unavailable. A
 * newer peer can still send a VMM rkey, so the import path below must own the
 * fd its caller dup'd, like the real implementation. */
void uct_rocm_base_vmm_init(void) { }
void uct_rocm_base_vmm_cleanup(void) { }

ucs_status_t uct_rocm_base_vmm_lookup_base(const void *ptr, void **base,
                                           size_t *size, uint64_t *reg_id)
{
    return UCS_ERR_NO_ELEM;
}

int uct_rocm_base_vmm_is_pooled(const void *base, size_t size)
{
    return 0;
}

int uct_rocm_base_vmm_range_overlaps(const void *addr, size_t length)
{
    return 0;
}

ucs_status_t uct_rocm_base_vmm_ensure_access(const void *ptr)
{
    return UCS_OK;
}

ucs_status_t uct_rocm_base_vmm_export_fd(void *base, int *fd_p)
{
    return UCS_ERR_UNSUPPORTED;
}

ucs_status_t uct_rocm_base_vmm_import_map(int fd, size_t length, void **va_p)
{
    close(fd);
    return UCS_ERR_UNSUPPORTED;
}

void uct_rocm_base_vmm_unmap(void *va, size_t length) { }
#endif
