// 1. 기존 검사 .cpp 파일 상단에 추가
#include <algorithm>
#include <chrono>
#include <climits>
#include <cstddef>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>
#include <omp.h>

// 2. 기존 검사 함수 안의 if (tVisPara.bUseAI) 블록 전체를 아래로 교체
if (tVisPara.bUseAI && TrayInfo.nSlotNumX > 0 && TrayInfo.nSlotNumY > 0)
{
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    const int cols = TrayInfo.nSlotNumX;
    const int rows = TrayInfo.nSlotNumY;
    if (rows > INT_MAX / cols)
        throw std::runtime_error("Tray slot count exceeds INT_MAX.");

    const int slots = rows * cols;
    const int limit = (std::min)(slots, omp_get_max_threads());
    const int workers = static_cast<int>((std::min)(
        contexts.size(), static_cast<std::size_t>(limit)));
    if (workers == 0)
        throw std::runtime_error("No inference contexts for the current model.");
    for (int i = 0; i < workers; ++i)
        if (!contexts[i])
            throw std::runtime_error("An inference context is null.");

    struct SlotResult
    {
        std::string className;
        double confidence = 0.0;
        double inferenceMs = 0.0;
        std::exception_ptr error;
    };
    std::vector<SlotResult> results(slots);
    const CString boardID(g_Vision.m_CIBInterfaceInfo[eCIBCam_3D].strBoardID);

    // 원래 코드의 보정 ON/OFF 양쪽에서 같은 중심 좌표를 사용했다.
    for (int y = 0; y < rows; ++y)
    {
        for (int x = 0; x < cols; ++x)
        {
            auto& roi = roiSocket[y][x];
            const int cx = static_cast<int>(lpCIB3DSlotResult->fSocketCenterSX[y][x]);
            const int cy = static_cast<int>(lpCIB3DSlotResult->fSocketCenterSY[y][x]);
            roi.SetOrgX(cx - roi.GetWidth() / 2);
            roi.SetOrgY(cy - roi.GetHeight() / 2);
        }
    }

    const auto ready = Clock::now();
    int actualWorkers = 0;
#pragma omp parallel num_threads(workers)
    {
        auto& context = *contexts[omp_get_thread_num()];
#pragma omp master
        {
            actualWorkers = omp_get_num_threads();
        }
#pragma omp for schedule(static)
        for (int slot = 0; slot < slots; ++slot)
        {
            const int y = slot / cols;
            const int x = slot % cols;
            auto& dst = results[slot];
            try
            {
                auto result = Infer(context, roiSocket[y][x]);
                dst.className = result.class_name;
                dst.confidence = result.confidence;
                dst.inferenceMs = result.inference_ms;
            }
            catch (...)
            {
                dst.error = std::current_exception();
            }
        }
    }
    const auto inferred = Clock::now();

    // 한 칸이라도 실패하면 기존 검사 함수의 오류 처리로 전달한다.
    for (const auto& r : results)
        if (r.error)
            std::rethrow_exception(r.error);

    double sumInferMs = 0.0;
    for (int slot = 0; slot < slots; ++slot)
    {
        const int y = slot / cols;
        const int x = slot % cols;
        const auto& r = results[slot];
        sumInferMs += r.inferenceMs;

        CString sinfer;
        LPCTSTR decision = _T("shift");
        if (r.className == "normal")
        {
            if (r.confidence > 0.6 && SYS_CFG.IsCLSUse())
            {
                lpCIB3DSlotResult->nStatus[y][x] = TRAY_DEFECT_GOOD;
                sinfer = _T("normal");
                decision = _T("good");
            }
            else
                sinfer = _T("normal_under");
        }
        else if (r.className == "shift")
        {
            if (!SYS_CFG.IsCLSUse())
                continue;
            lpCIB3DSlotResult->nStatus[y][x] = TRAY_DEFECT_SHIFTCHIP;
            sinfer = _T("shift");
        }
        else if (r.className == "empty")
        {
            sinfer = _T("empty");
            decision = _T("empty");
        }
        else
        {
            if (r.confidence > 0.6 && SYS_CFG.IsCLSUse())
            {
                lpCIB3DSlotResult->nStatus[y][x] = TRAY_DEFECT_DOUBLECHIP;
                sinfer = _T("double");
                decision = _T("double");
            }
            else
                sinfer = _T("double_under");
        }

        CString sname;
        sname.Format(_T("%s_%d_%d_shift to %s.bmp"),
                     boardID.GetString(), x, y, sinfer.GetString());
        SaveCropImage(eCLTCam_CIB_3D, RECOG_CIB3D_CHIP_STAT, sname, sinfer, roiSocket[y][x]);
        VIS_CIB_3D(_T("[DEEP][%d_%d] Result : shift -> %s"), x, y, decision);
    }

    const auto end = Clock::now();
    using Ms = std::chrono::duration<double, std::milli>;
    VIS_CIB_3D(_T("[DEEP] slots=%d workers=%d prepare=%.3fms infer_wall=%.3fms post_save=%.3fms total=%.3fms infer_sum=%.3fms"),
               slots, actualWorkers, Ms(ready - start).count(), Ms(inferred - ready).count(),
               Ms(end - inferred).count(), Ms(end - start).count(), sumInferMs);
}
