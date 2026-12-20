use std::path::PathBuf;
use std::process::{Child, Command};
use std::sync::Mutex;
use tauri::{Manager, State};

struct HubSupervisor(Mutex<Option<Child>>);

fn hub_root_dir() -> PathBuf {
    std::env::var("REBOT_HUB_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("/home/tony/wey/rebot_developer/rebot_hub"))
}

fn terminate_gracefully(mut child: Child) {
    #[cfg(unix)]
    {
        let pid = child.id().to_string();
        let _ = Command::new("kill").args(["-TERM", &pid]).status();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(16);
        while std::time::Instant::now() < deadline {
            if let Ok(Some(_)) = child.try_wait() {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
    }
    let _ = child.kill();
    let _ = child.wait();
}

#[tauri::command]
fn start_hub_backend(
    state: State<'_, HubSupervisor>,
    backend: Option<String>,
    port: Option<u16>,
    real_sensors: Option<bool>,
) -> Result<String, String> {
    let mut guard = state.0.lock().map_err(|e| e.to_string())?;
    if let Some(child) = guard.as_mut() {
        if child.try_wait().map_err(|e| e.to_string())?.is_none() {
            return Ok("already_running".to_string());
        }
    }
    let root = hub_root_dir();
    let rebot_bin = root.join(".envs/hub/bin/rebot");
    let backend_arg = backend.unwrap_or_else(|| "mujoco".to_string());
    let port_arg = port.unwrap_or(8080).to_string();
    let sensor_flag = if real_sensors.unwrap_or(backend_arg == "real") {
        "--real-sensors"
    } else {
        "--mock-sensors"
    };

    let child = Command::new(rebot_bin)
        .current_dir(&root)
        .args(["up", "--backend", &backend_arg, "--port", &port_arg, sensor_flag])
        .spawn()
        .map_err(|e| format!("Failed to spawn rebot up: {}", e))?;
    *guard = Some(child);
    Ok(format!("started:{}:{}", backend_arg, port_arg))
}

#[tauri::command]
fn stop_hub_backend(state: State<'_, HubSupervisor>) -> Result<String, String> {
    let mut guard = state.0.lock().map_err(|e| e.to_string())?;
    if let Some(child) = guard.take() {
        terminate_gracefully(child);
    }
    Ok("stopped".to_string())
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .manage(HubSupervisor(Mutex::new(None)))
        .invoke_handler(tauri::generate_handler![start_hub_backend, stop_hub_backend])
        .on_window_event(|window, event| {
            if let tauri::WindowEvent::CloseRequested { .. } = event {
                let state = window.state::<HubSupervisor>();
                if let Ok(mut guard) = state.0.lock() {
                    if let Some(child) = guard.take() {
                        terminate_gracefully(child);
                    }
                }
            }
        })
        .run(tauri::generate_context!())
        .expect("error while running ReBot Hub Studio Tauri application");
}
