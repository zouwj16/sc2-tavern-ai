/* Only the newly owned editor process is patched. Unlike the game's IAT-only
 * guard, the editor guard also covers UI calls from editor DLLs/plugins. No
 * global Windows hook is installed and no other process is modified. */
#define install unused_editor_iat_install
#define DllMain unused_editor_iat_main
#include "window_guard.c"
#undef install
#undef DllMain
#include <tlhelp32.h>
#include "MinHook.h"

static HINSTANCE editor_instance;
static __thread HHOOK editor_cbt;
static __thread HWND editor_focus;
static __thread HWND editor_active;
/* Keep the editor's own command context usable while real Windows focus and
 * activation stay with the user. These handles are local to its UI thread. */
static HWND WINAPI editor_set_focus(HWND window) {
    HWND previous=editor_focus;
    if(window==previous) return previous;
    editor_focus=window;
    if(previous && IsWindow(previous)) SendMessageW(previous,WM_KILLFOCUS,(WPARAM)window,0);
    if(window && IsWindow(window)) SendMessageW(window,WM_SETFOCUS,(WPARAM)previous,0);
    return previous;
}
static HWND WINAPI editor_get_focus(void) { return IsWindow(editor_focus) ? editor_focus : NULL; }
static HWND WINAPI editor_set_active(HWND window) {
    HWND previous=editor_active;
    if(window==previous) return previous;
    editor_active=window;
    if(previous && IsWindow(previous)) PostMessageW(previous,WM_ACTIVATE,WA_INACTIVE,(LPARAM)window);
    if(window && IsWindow(window)) PostMessageW(window,WM_ACTIVATE,WA_ACTIVE,(LPARAM)previous);
    return previous;
}
static HWND WINAPI editor_get_active(void) { return IsWindow(editor_active) ? editor_active : NULL; }
static void guard_log(const char *stage,int status) {
    char path[MAX_PATH],line[192];HANDLE file;DWORD written;unsigned size;
    GetTempPathA(MAX_PATH,path);strcat(path,"SC2NN-editor-guard.log");
    file=CreateFileA(path,FILE_APPEND_DATA,FILE_SHARE_READ|FILE_SHARE_WRITE,NULL,OPEN_ALWAYS,FILE_ATTRIBUTE_NORMAL,NULL);
    if(file==INVALID_HANDLE_VALUE) return;
    size=(unsigned)sprintf(line,"pid=%lu %s status=%d\r\n",GetCurrentProcessId(),stage,status);
    WriteFile(file,line,size,&written,NULL);CloseHandle(file);
}
static LRESULT CALLBACK editor_cbt_proc(int code,WPARAM w,LPARAM l) {
    if(code==HCBT_ACTIVATE || code==HCBT_SETFOCUS) return 1;
    if(code==HCBT_CREATEWND) {
        CBT_CREATEWND *created=(CBT_CREATEWND*)l;
        if(!(created->lpcs->style&WS_CHILD)) {
            created->lpcs->style&=~WS_VISIBLE;
            created->lpcs->dwExStyle=(created->lpcs->dwExStyle|WS_EX_NOACTIVATE|WS_EX_TOOLWINDOW)&~WS_EX_APPWINDOW;
        }
    }
    return CallNextHookEx(editor_cbt,code,w,l);
}
static BOOL prepare_editor_thread(void) {
    MSG message;
    if(editor_cbt) return TRUE;
    /* A suspended entry-point thread is not yet a GUI thread. Establish its
     * queue when it first creates a window, then block activation before the
     * underlying window creation runs (including dialog internals). */
    PeekMessageW(&message,NULL,0,0,PM_NOREMOVE);
    editor_cbt=SetWindowsHookExW(WH_CBT,editor_cbt_proc,editor_instance,GetCurrentThreadId());
    guard_log("thread CBT",editor_cbt ? 0 : GetLastError());
    return editor_cbt!=NULL;
}
static HWND WINAPI editor_create_w(DWORD ex,LPCWSTR name,LPCWSTR title,DWORD style,int x,int y,int w,int h,HWND parent,HMENU menu,HINSTANCE instance,LPVOID param) {
    if(!prepare_editor_thread()) return NULL;
    return quiet_create_w(ex,name,title,style,x,y,w,h,parent,menu,instance,param);
}
static HWND WINAPI editor_create_a(DWORD ex,LPCSTR name,LPCSTR title,DWORD style,int x,int y,int w,int h,HWND parent,HMENU menu,HINSTANCE instance,LPVOID param) {
    if(!prepare_editor_thread()) return NULL;
    return quiet_create_a(ex,name,title,style,x,y,w,h,parent,menu,instance,param);
}
static BOOL hook_api(HMODULE user,const char *name,LPVOID *original) {
    LPVOID target=(LPVOID)GetProcAddress(user,name);
    FARPROC guard=replacement(name);
    if(!strcmp(name,"SetFocus")) guard=(FARPROC)editor_set_focus;
    if(!strcmp(name,"GetFocus")) guard=(FARPROC)editor_get_focus;
    if(!strcmp(name,"SetActiveWindow")) guard=(FARPROC)editor_set_active;
    if(!strcmp(name,"GetActiveWindow")) guard=(FARPROC)editor_get_active;
    if(!strcmp(name,"CreateWindowExW")) guard=(FARPROC)editor_create_w;
    if(!strcmp(name,"CreateWindowExA")) guard=(FARPROC)editor_create_a;
    MH_STATUS status=target && guard ? MH_CreateHook(target,(LPVOID)guard,original) : MH_ERROR_FUNCTION_NOT_FOUND;
    guard_log(name,status);
    return status==MH_OK;
}
BOOL WINAPI DllMain(HINSTANCE instance,DWORD reason,LPVOID reserved) {
    if(reason==DLL_PROCESS_ATTACH) {
        HMODULE user=GetModuleHandleW(L"user32.dll");
        HANDLE ready;
        wchar_t event_name[96];
        const char *block[]={"SetForegroundWindow","BringWindowToTop","SetActiveWindow","GetActiveWindow","SetFocus","GetFocus",
            "SwitchToThisWindow","ClipCursor","SetCursorPos","SetCapture","FlashWindow","FlashWindowEx"};
        unsigned i;
        DisableThreadLibraryCalls(instance);
        editor_instance=instance;
        if(!user || MH_Initialize()!=MH_OK) { guard_log("initialize",-1);return FALSE; }
        for(i=0;i<sizeof(block)/sizeof(block[0]);i++) if(!hook_api(user,block[i],NULL)) return FALSE;
        if(!hook_api(user,"ShowWindow",(LPVOID*)&real_show) ||
           !hook_api(user,"ShowWindowAsync",(LPVOID*)&real_show_async) ||
           !hook_api(user,"SetWindowPos",(LPVOID*)&real_position) ||
           !hook_api(user,"CreateWindowExW",(LPVOID*)&real_create_w) ||
           !hook_api(user,"CreateWindowExA",(LPVOID*)&real_create_a)) return FALSE;
        { MH_STATUS status=MH_EnableHook(MH_ALL_HOOKS);guard_log("enable",status);if(status!=MH_OK) return FALSE; }
        swprintf(event_name,96,L"Local\\SC2NNWindowGuard_%lu",GetCurrentProcessId());
        ready=OpenEventW(EVENT_MODIFY_STATE,FALSE,event_name);
        if(!ready) return FALSE;
        SetEvent(ready);CloseHandle(ready);
    }
    return TRUE;
}
