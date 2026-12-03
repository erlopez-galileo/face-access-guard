document.getElementById("login-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const form = new FormData(event.currentTarget);
  const response = await fetch("/api/auth/login", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({
      username: form.get("username"),
      password: form.get("password"),
    }),
  });
  if (!response.ok) {
    document.getElementById("login-error").textContent = "Usuario o contraseña inválidos";
    return;
  }
  window.location.href = "/";
});
