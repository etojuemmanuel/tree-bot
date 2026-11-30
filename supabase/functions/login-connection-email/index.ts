const corsHeaders = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Headers":
    "authorization, x-client-info, apikey, content-type",
  "Access-Control-Allow-Methods": "POST, OPTIONS",
};

function response(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: {
      ...corsHeaders,
      "Content-Type": "application/json",
      "Cache-Control": "no-store",
    },
  });
}

function escapeHtml(value: string) {
  return value.replace(/[&<>"']/g, (char) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
  })[char] ?? char);
}

Deno.serve(async (req) => {
  if (req.method === "OPTIONS") {
    return new Response("ok", { headers: corsHeaders });
  }

  if (req.method !== "POST") {
    return response({ error: "Method not allowed" }, 405);
  }

  const authorization = req.headers.get("Authorization") ?? "";
  if (!authorization.startsWith("Bearer ")) {
    return response({ error: "Authentication required" }, 401);
  }

  const supabaseUrl = Deno.env.get("SUPABASE_URL");
  const anonKey = Deno.env.get("SUPABASE_ANON_KEY");
  const resendKey = Deno.env.get("RESEND_API_KEY");
  const fromEmail = Deno.env.get("RESEND_FROM_EMAIL");
  const serverUrl = Deno.env.get("TREEBOT_SERVER_URL");

  if (!supabaseUrl || !anonKey || !resendKey || !fromEmail || !serverUrl) {
    console.error("A required email function setting is missing.");
    return response({ error: "Email service is not configured" }, 503);
  }

  let parsedServerUrl: URL;
  try {
    parsedServerUrl = new URL(serverUrl);
    if (
      parsedServerUrl.protocol !== "https:" ||
      parsedServerUrl.username ||
      parsedServerUrl.password ||
      ["localhost", "127.0.0.1", "::1"].includes(parsedServerUrl.hostname)
    ) {
      throw new Error("Invalid server URL");
    }
  } catch {
    return response({ error: "A valid private HTTPS server URL is required" }, 503);
  }

  // Verify the caller's Supabase access token. Never trust an email
  // address supplied in the request body.
  const userResponse = await fetch(`${supabaseUrl}/auth/v1/user`, {
    headers: {
      apikey: anonKey,
      Authorization: authorization,
    },
  });

  if (!userResponse.ok) {
    return response({ error: "Invalid or expired login session" }, 401);
  }

  const user = await userResponse.json();
  const email = typeof user.email === "string" ? user.email : "";

  if (!email || !email.includes("@")) {
    return response({ error: "Your account has no valid email address" }, 400);
  }

  const safeUrl = escapeHtml(parsedServerUrl.toString().replace(/\/+$/, ""));
  const html = `
    <div style="font-family:Arial,sans-serif;max-width:600px;margin:auto;color:#17252b">
      <h2 style="color:#15966d">TreeBot login successful</h2>
      <p>You have successfully signed in to your TreeBot mobile account.</p>
      <h3>Your private backend server address</h3>
      <p style="padding:14px;background:#f1f5f4;border-radius:8px">
        <a href="${safeUrl}">${safeUrl}</a>
      </p>
      <p>Open TreeBot, go to the connection screen, and enter this server address.</p>
      <p>Your app authenticates securely using your existing TreeBot account.
      This email does not contain your password or authentication tokens.</p>
      <p style="color:#68777c;font-size:12px">
        If you did not sign in, secure your TreeBot account immediately.
      </p>
    </div>`;

  const emailResponse = await fetch("https://api.resend.com/emails", {
    method: "POST",
    headers: {
      Authorization: `Bearer ${resendKey}`,
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      from: fromEmail,
      to: [email],
      subject: "Your TreeBot connection details",
      html,
      text:
        `TreeBot login successful.\n\n` +
        `Private backend server: ${parsedServerUrl.toString().replace(/\/+$/, "")}\n\n` +
        `Enter this address on the TreeBot connection screen. ` +
        `Your app authenticates using your existing account.`,
    }),
  });

  if (!emailResponse.ok) {
    console.error("Resend delivery failed:", emailResponse.status);
    return response({ error: "Email delivery failed" }, 502);
  }

  return response({ success: true });
});
