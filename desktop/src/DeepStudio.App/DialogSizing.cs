using System.Runtime.InteropServices;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Data;
using System.Windows.Interop;
using System.Windows.Media;
using System.Windows.Threading;

namespace DeepStudio.App;

internal static class DialogSizing
{
    // Also covers dialogs created in code and the ownerless setup windows.
    internal static void Register() =>
        EventManager.RegisterClassHandler(typeof(Window), FrameworkElement.LoadedEvent, new RoutedEventHandler(OnLoaded));

    private static void OnLoaded(object sender, RoutedEventArgs args)
    {
        if (sender is not Window dialog || dialog is MainWindow) return;
        var handle = new WindowInteropHelper(dialog).Handle;
        if (handle == 0) return;

        var minimum = new Size(dialog.MinWidth, dialog.MinHeight);
        var maximum = new Size(dialog.MaxWidth, dialog.MaxHeight);
        nint monitor = 0;
        bool pending = false;

        void Fit()
        {
            pending = false;
            if (!dialog.IsLoaded || dialog.WindowState != WindowState.Normal) return;
            monitor = MonitorFromWindow(handle, MonitorDefaultToNearest);
            var info = new MonitorInfo { Size = Marshal.SizeOf<MonitorInfo>() };
            if (monitor == 0 || !GetMonitorInfoW(monitor, ref info)) return;
            var work = info.Work.Bounds;
            if (work.Width <= 0 || work.Height <= 0) return;

            // WPF dimensions include the frame and are in DIPs. Keep desktop coordinates
            // in physical pixels, especially on monitors left of a different-DPI primary.
            var dpi = VisualTreeHelper.GetDpi(dialog);
            var limit = WorkSize(work, dpi);
            if (minimum.Width > limit.Width || minimum.Height > limit.Height)
                PreserveMinimumLayout(dialog, handle, minimum, dpi);
            else if (dialog.SizeToContent == SizeToContent.Height && dialog.ActualHeight >= limit.Height &&
                     dialog.Content is StackPanel form)
            {
                // Setup and validation dialogs can grow as text appears, with no declared minimum.
                var scroll = new ScrollViewer { VerticalScrollBarVisibility = ScrollBarVisibility.Auto };
                dialog.Content = scroll;
                scroll.Content = form;
            }
            dialog.MinWidth = Math.Min(minimum.Width, limit.Width);
            dialog.MinHeight = Math.Min(minimum.Height, limit.Height);
            dialog.MaxWidth = Math.Min(maximum.Width, limit.Width);
            dialog.MaxHeight = Math.Min(maximum.Height, limit.Height);
            dialog.UpdateLayout();

            if (!GetWindowRect(handle, out var rect)) return;
            var fitted = FitBounds(rect.Bounds, work);
            if (fitted != rect.Bounds)
                SetWindowPos(handle, 0, fitted.X, fitted.Y, fitted.Width, fitted.Height, NoZOrder | NoActivate);
        }

        // Wait for WPF to apply the suggested DPI bounds. Do not snap back on every drag.
        void ScheduleFit()
        {
            if (pending) return;
            pending = true;
            dialog.Dispatcher.InvokeAsync(Fit, DispatcherPriority.Loaded);
        }

        Fit();
        dialog.DpiChanged += (_, _) => ScheduleFit();
        dialog.StateChanged += (_, _) => ScheduleFit();
        dialog.LocationChanged += (_, _) =>
        {
            if (MonitorFromWindow(handle, MonitorDefaultToNearest) != monitor) ScheduleFit();
        };
        if (dialog.SizeToContent != SizeToContent.Manual)
            dialog.SizeChanged += (_, _) => ScheduleFit();
    }

    // Only when even the declared minimum cannot fit, scroll the original client area.
    // Keep a finite viewport for star-sized grids, data grids and existing inner scrollers.
    private static void PreserveMinimumLayout(Window dialog, nint handle, Size minimum, DpiScale dpi)
    {
        if (dialog.Content is not FrameworkElement content || content is ScrollViewer ||
            !GetWindowRect(handle, out var frame) || !GetClientRect(handle, out var client)) return;
        var scroll = new ScrollViewer
        {
            HorizontalScrollBarVisibility = ScrollBarVisibility.Auto,
            VerticalScrollBarVisibility = ScrollBarVisibility.Auto
        };
        var panel = new Grid
        {
            MinWidth = Math.Max(0, minimum.Width - (frame.Bounds.Width - client.Bounds.Width) / dpi.DpiScaleX),
            MinHeight = Math.Max(0, minimum.Height - (frame.Bounds.Height - client.Bounds.Height) / dpi.DpiScaleY)
        };
        panel.SetBinding(FrameworkElement.WidthProperty, new Binding(nameof(scroll.ViewportWidth)) { Source = scroll });
        panel.SetBinding(FrameworkElement.HeightProperty, new Binding(nameof(scroll.ViewportHeight)) { Source = scroll });
        // A loaded window's ContentPresenter may still own the previous visual until layout.
        dialog.Content = null;
        dialog.UpdateLayout();
        panel.Children.Add(content);
        scroll.Content = panel;
        dialog.Content = scroll;
    }

    private static Size WorkSize(Int32Rect work, DpiScale dpi) =>
        new(Math.Floor(work.Width / dpi.DpiScaleX), Math.Floor(work.Height / dpi.DpiScaleY));

    private static Int32Rect FitBounds(Int32Rect window, Int32Rect work)
    {
        int width = Math.Min(window.Width, work.Width), height = Math.Min(window.Height, work.Height);
        return new(Math.Clamp(window.X, work.X, work.X + work.Width - width),
            Math.Clamp(window.Y, work.Y, work.Y + work.Height - height), width, height);
    }

    internal static void VerifyGeometry()
    {
        var work = new Int32Rect(-1366, 40, 1366, 728);
        var inside = new Int32Rect(-980, 90, 450, 320);
        if (WorkSize(work, new DpiScale(1.25, 1.25)) != new Size(1092, 582) ||
            FitBounds(inside, work) != inside ||
            FitBounds(new(-1400, 0, 1600, 800), work) != work ||
            FitBounds(new(-150, 600, 400, 250), work) != new Int32Rect(-400, 518, 400, 250))
            throw new InvalidOperationException("Dialog work-area sizing failed.");
    }

    private const uint MonitorDefaultToNearest = 2, NoZOrder = 4, NoActivate = 16;

    [StructLayout(LayoutKind.Sequential)]
    private struct NativeRect
    {
        public int Left, Top, Right, Bottom;
        public readonly Int32Rect Bounds => new(Left, Top, Right - Left, Bottom - Top);
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct MonitorInfo
    {
        public int Size;
        public NativeRect Monitor, Work;
        public uint Flags;
    }

    [DllImport("user32.dll")]
    [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    private static extern nint MonitorFromWindow(nint handle, uint flags);

    [DllImport("user32.dll", ExactSpelling = true)]
    [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    private static extern bool GetMonitorInfoW(nint monitor, ref MonitorInfo info);

    [DllImport("user32.dll")]
    [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    private static extern bool GetWindowRect(nint handle, out NativeRect rect);

    [DllImport("user32.dll")]
    [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    private static extern bool GetClientRect(nint handle, out NativeRect rect);

    [DllImport("user32.dll")]
    [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    private static extern bool SetWindowPos(nint handle, nint insertAfter, int x, int y, int width, int height, uint flags);
}
